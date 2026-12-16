"""Strict version-1 cited-answer JSON. Retrieved text is an explicit result artifact."""

import json
from dataclasses import asdict
from typing import Any

from chronorag.contracts.models import Answer, ResultState, RetrievalResult
from chronorag.contracts.serialization import dump_result, load_result
from chronorag.contracts.temporal import parse_timestamp, timestamp
from chronorag.errors import ContractError
from chronorag.generation.contracts import MODEL_ID, PROMPT_VERSION, AnswerResult


def dump_answer(result: AnswerResult) -> str:
    rows = json.loads(
        dump_result(
            RetrievalResult(
                result.answer.query_id,
                result.collection,
                ResultState.COMPLETE if result.evidence else ResultState.EMPTY,
                result.evidence,
            )
        )
    )
    answer = asdict(result.answer)
    answer.pop("query_id")
    payload = {
        "schema_version": 1,
        "kind": "answer_result",
        "query_id": result.answer.query_id,
        "collection": result.collection,
        "state": result.state.value,
        "answer": answer,
        "evidence": rows["evidence"],
        "diagnostics": [asdict(d) for d in result.diagnostics],
        "unknown_validity": result.unknown_validity,
        "as_of": timestamp(result.as_of),
        "known_at": timestamp(result.known_at),
        "model": MODEL_ID,
        "prompt_version": PROMPT_VERSION,
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, allow_nan=False)
    if len(encoded.encode("utf-8")) > 1_048_576:
        raise ContractError("answer result exceeds 1 MiB")
    return encoded


def load_answer(encoded: str) -> AnswerResult:
    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        row: dict[str, Any] = {}
        for key, value in pairs:
            if key in row:
                raise ContractError("duplicate answer field")
            row[key] = value
        return row

    try:
        if len(encoded.encode("utf-8")) > 1_048_576:
            raise ContractError("answer result exceeds 1 MiB")
        data = json.loads(encoded, object_pairs_hook=unique)
        keys = {
            "schema_version",
            "kind",
            "query_id",
            "collection",
            "state",
            "answer",
            "evidence",
            "diagnostics",
            "unknown_validity",
            "as_of",
            "known_at",
            "model",
            "prompt_version",
        }
        if (
            not isinstance(data, dict)
            or set(data) != keys
            or type(data["schema_version"]) is not int
            or data["schema_version"] != 1
        ):
            raise ContractError("unsupported answer schema")
        if (
            data["kind"] != "answer_result"
            or data["model"] != MODEL_ID
            or data["prompt_version"] != PROMPT_VERSION
        ):
            raise ContractError("unsupported answer kind or model configuration")
        answer = data["answer"]
        if (
            not isinstance(answer, dict)
            or set(answer) != {"text", "evidence_ids", "abstained", "reason"}
            or not isinstance(answer["evidence_ids"], list)
        ):
            raise ContractError("invalid answer object")
        record = Answer(
            data["query_id"], **(answer | {"evidence_ids": tuple(answer["evidence_ids"])})
        )
        state = (
            ResultState.PARTIAL
            if data["diagnostics"]
            else (ResultState.COMPLETE if data["evidence"] else ResultState.EMPTY)
        )
        evidence = load_result(
            json.dumps(
                {
                    "schema_version": 1,
                    "kind": "retrieval_result",
                    "query_id": data["query_id"],
                    "collection": data["collection"],
                    "state": state.value,
                    "evidence": data["evidence"],
                    "diagnostics": data["diagnostics"],
                }
            )
        )
        return AnswerResult(
            data["collection"],
            record,
            ResultState(data["state"]),
            parse_timestamp(data["as_of"]),
            parse_timestamp(data["known_at"]),
            evidence.evidence,
            evidence.diagnostics,
            data["unknown_validity"],
        )
    except ContractError:
        raise
    except (ValueError, TypeError, KeyError, UnicodeError, RecursionError) as error:
        raise ContractError("invalid answer result") from error
