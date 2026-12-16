"""Bounded local datasets. Labels are never included in document text."""

import hashlib
import json
from pathlib import Path
from typing import Any

from chronorag.contracts.temporal import Validity, parse_timestamp
from chronorag.errors import ContractError
from chronorag.evaluation.contracts import Case, Corpus, Dataset, Document, EvaluationConfig, Fact


def _date(value: str | None) -> Any:
    return parse_timestamp(value) if value is not None else None


def _hash(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()[:24]


def _split(identity: str) -> str:
    return "test" if int(_hash(identity), 16) % 5 == 0 else "dev"


def _object(value: Any, allowed: set[str], required: set[str]) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) - allowed or not required <= set(value):
        raise ContractError("invalid dataset object fields")
    return value


def _custom(data: Any, digest: str) -> Dataset:
    data = _object(
        data,
        {"schema_version", "name", "version", "license", "source", "corpora", "cases"},
        {"schema_version", "name", "version", "license", "source", "corpora", "cases"},
    )
    if type(data["schema_version"]) is not int or data["schema_version"] != 1:
        raise ContractError("unsupported dataset schema")
    corpora = []
    for item in data["corpora"]:
        item = _object(item, {"id", "documents", "annotated"}, {"id", "documents"})
        documents = []
        for doc in item["documents"]:
            doc = _object(
                doc, {"id", "revision", "text", "facts", "deleted"}, {"id", "revision", "text"}
            )
            facts = []
            for fact in doc.get("facts", []):
                fact = _object(
                    fact,
                    {"subject", "predicate", "object", "valid_from", "valid_until"},
                    {"subject", "predicate", "object"},
                )
                facts.append(
                    Fact(
                        fact["subject"],
                        fact["predicate"],
                        fact["object"],
                        Validity(_date(fact.get("valid_from")), _date(fact.get("valid_until"))),
                    )
                )
            documents.append(
                Document(
                    doc["id"], doc["revision"], doc["text"], tuple(facts), doc.get("deleted", False)
                )
            )
        corpora.append(Corpus(item["id"], tuple(documents), item.get("annotated", False)))
    cases = []
    for item in data["cases"]:
        item = _object(
            item,
            {
                "id",
                "corpus",
                "split",
                "question",
                "relevance",
                "answers",
                "should_abstain",
                "as_of",
                "known_at",
                "known_after",
                "start",
                "end",
            },
            {"id", "corpus", "split", "question", "relevance"},
        )
        values = dict(item)
        if not isinstance(item.get("answers", []), list):
            raise ContractError("reference answers must be a JSON array")
        values["relevance"] = tuple(item["relevance"].items())
        values["answers"] = tuple(item.get("answers", []))
        for field in ("as_of", "known_at"):
            values[field] = _date(item.get(field))
        cases.append(Case(**values))
    return Dataset(
        data["name"],
        data["version"],
        digest,
        data["license"],
        data["source"],
        tuple(corpora),
        tuple(cases),
    )


def _public(data: Any, digest: str, config: EvaluationConfig) -> Dataset:
    if not isinstance(data, list) or not data or any(not isinstance(row, dict) for row in data):
        raise ContractError("public dataset must be a JSON array of objects")
    hotpot = config.dataset_format == "hotpotqa"
    if hotpot and config.dataset_variant != "distractor":
        raise ContractError("only labeled HotpotQA distractor contexts are supported")
    if not hotpot and config.dataset_variant not in {"s-cleaned", "oracle"}:
        raise ContractError("LongMemEval supports s-cleaned or generation-only oracle")
    oracle = not hotpot and config.dataset_variant == "oracle"
    if oracle and config.mode != "answer":
        raise ContractError("oracle contexts cannot measure retrieval quality")
    id_field = "_id" if hotpot else "question_id"
    indexed = {row[id_field]: row for row in data}
    if len(indexed) != len(data):
        raise ContractError("duplicate public query ID")
    ids = config.case_ids or tuple(sorted(indexed)[:8])
    if len(ids) > 16 or not set(ids) <= set(indexed):
        raise ContractError("select at most 16 existing public query IDs")
    corpora, cases = [], []
    for identity in ids:
        row = indexed[identity]
        cid = "q-" + _hash(identity)
        documents, labels = [], {}
        if hotpot:
            if not isinstance(row["answer"], str):
                raise ContractError("HotpotQA requires labeled examples")
            context = row["context"]
            if not isinstance(context, list) or len(context) != 10:
                raise ContractError("HotpotQA distractor examples require ten paragraphs")
            supports = row["supporting_facts"]
            titles = dict(context)
            if len(titles) != len(context):
                raise ContractError("duplicate context title")
            for title, sentence in supports:
                if (
                    title not in titles
                    or type(sentence) is not int
                    or not 0 <= sentence < len(titles[title])
                ):
                    raise ContractError("supporting sentence is outside the context")
                labels["doc-" + _hash(title) + "@v1"] = 1
            for title, sentences in context:
                if (
                    not isinstance(title, str)
                    or not isinstance(sentences, list)
                    or any(not isinstance(s, str) for s in sentences)
                ):
                    raise ContractError("invalid HotpotQA paragraph")
                documents.append(
                    Document("doc-" + _hash(title), "v1", title + "\n" + "".join(sentences))
                )
        else:
            sessions, session_ids, dates = (
                row["haystack_sessions"],
                row["haystack_session_ids"],
                row["haystack_dates"],
            )
            if not len(sessions) == len(session_ids) == len(dates) or len(set(session_ids)) != len(
                session_ids
            ):
                raise ContractError("LongMemEval session metadata does not align")
            if not set(row["answer_session_ids"]) <= set(session_ids):
                raise ContractError("LongMemEval answer session is missing")
            for sid, date, turns in zip(session_ids, dates, sessions, strict=True):
                if not isinstance(date, str) or not isinstance(turns, list):
                    raise ContractError("invalid conversation session")
                # Conversation dates are descriptive text, not fact-validity assertions.
                text = ["Session date: " + date]
                for turn in turns:
                    if turn["role"] not in {"user", "assistant"} or not isinstance(
                        turn["content"], str
                    ):
                        raise ContractError("invalid conversation turn")
                    text.append(turn["role"] + ": " + turn["content"])
                doc = Document("session-" + _hash(sid), "v1", "\n".join(text))
                documents.append(doc)
                if sid in row["answer_session_ids"]:
                    labels[doc.key] = 1
        corpora.append(Corpus(cid, tuple(documents)))
        answer = row["answer"]
        if not isinstance(answer, str):
            raise ContractError("reference answer must be text")
        cases.append(
            Case(
                cid,
                cid,
                _split(identity),
                row["question"],
                tuple(labels.items()),
                (answer,),
                identity.endswith("_abs") if not hotpot else False,
            )
        )
    return Dataset(
        config.dataset_format,
        config.dataset_version,
        digest,
        "CC-BY-SA-4.0" if hotpot else "MIT",
        "https://hotpotqa.github.io/"
        if hotpot
        else "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/tree/98d7416c24c778c2fee6e6f3006e7a073259d48f",
        tuple(corpora),
        tuple(cases),
        oracle=oracle,
        label_scope="support_only",
    )


def load_dataset(config: EvaluationConfig) -> Dataset:
    try:
        path: Path = config.dataset_path
        with path.open("rb") as stream:
            raw = stream.read(67_108_865)
        if len(raw) > 67_108_864:
            raise ContractError(
                "dataset JSON exceeds 64 MiB; use an independently prepared, hashed subset"
            )
        digest = hashlib.sha256(raw).hexdigest()
        if digest != config.dataset_sha256:
            raise ContractError("dataset SHA-256 differs from the frozen configuration")

        def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
            result: dict[str, Any] = {}
            for key, value in pairs:
                if key in result:
                    raise ContractError("duplicate JSON object key")
                result[key] = value
            return result

        data = json.loads(raw, object_pairs_hook=unique)
        result = (
            _custom(data, digest)
            if config.dataset_format == "chronorag"
            else _public(data, digest, config)
        )
        if config.dataset_format == "chronorag" and result.version != config.dataset_version:
            raise ContractError("dataset version differs from configuration")
        if config.dataset_format == "chronorag" and not set(config.case_ids) <= {
            c.id for c in result.cases
        }:
            raise ContractError("selected query ID is missing")
        if not any(
            c.split == config.split
            and (
                not config.case_ids
                or c.id in config.case_ids
                or config.dataset_format != "chronorag"
            )
            for c in result.cases
        ):
            raise ContractError("selected split has no cases")
        return result
    except ContractError:
        raise
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        IndexError,
        RecursionError,
    ) as error:
        raise ContractError("invalid or unavailable local evaluation dataset") from error
