"""Offline annotation validation. This format is never a retrieval corpus or prompt."""

import argparse
import hashlib
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from chronorag.contracts.temporal import parse_timestamp
from chronorag.errors import ChronoRAGError, ContractError, ErrorCode

CATEGORIES = {
    "dependency",
    "decision",
    "impact",
    "ambiguity",
    "unanswerable",
    "multi_hop",
    "historical",
}
ROW_FIELDS = {
    "schema_version",
    "id",
    "family",
    "category",
    "split",
    "question",
    "reference_answer",
    "required_claims",
    "acceptable_alternatives",
    "response_mode",
    "should_abstain",
    "temporal",
    "evidence",
    "annotation",
}
EVIDENCE_FIELDS = {
    "commit",
    "path",
    "source_sha256",
    "start_line",
    "end_line",
    "span_sha256",
    "url",
    "role",
    "grade",
}


def _read(path: Path, maximum: int) -> bytes:
    try:
        with path.open("rb") as stream:
            raw = stream.read(maximum + 1)
    except OSError as error:
        raise ContractError("annotation resource is unavailable") from error
    if len(raw) > maximum:
        raise ContractError("annotation resource exceeds its byte limit")
    return raw


def _json(raw: bytes) -> Any:
    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ContractError("duplicate annotation JSON key")
            result[key] = value
        return result

    try:
        return json.loads(raw, object_pairs_hook=unique)
    except (ValueError, UnicodeError, RecursionError) as error:
        raise ContractError("invalid annotation JSON") from error


def _object(value: Any, fields: set[str]) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != fields:
        raise ContractError("annotation object has missing or unknown fields")
    return value


def _text(value: Any, maximum: int = 8192) -> None:
    if not isinstance(value, str) or not value.strip() or "\x00" in value or len(value) > maximum:
        raise ContractError("invalid annotation text")


def _identifier(value: Any) -> None:
    if not isinstance(value, str) or re.fullmatch(r"[a-z0-9][a-z0-9-]{0,159}", value) is None:
        raise ContractError("invalid annotation identity")


def _digest(value: Any) -> None:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ContractError("invalid annotation SHA-256")


def _local_path(root: Path, value: Any) -> Path:
    _text(value, 512)
    path = (root / Path(value)).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ContractError("annotation path is outside the dataset workspace")
    return path


def validate_rows(
    rows: list[dict[str, Any]], scope: dict[str, Any], split: str, source_root: Path | None = None
) -> None:
    if split not in {"dev", "test"} or not 1 <= len(rows) <= 100:
        raise ContractError("one annotation split requires one through 100 rows")
    sources = {(s["commit"], f["path"]): f for s in scope["snapshots"] for f in s["files"]}
    seen, questions = set(), set()
    for row in rows:
        _object(row, ROW_FIELDS)
        _identifier(row["id"])
        _identifier(row["family"])
        if (
            type(row["schema_version"]) is not int
            or row["schema_version"] != 1
            or row["split"] != split
        ):
            raise ContractError("annotation schema or split mismatch")
        if row["category"] not in CATEGORIES or row["response_mode"] not in {
            "answer",
            "qualify",
            "abstain",
            "clarify",
        }:
            raise ContractError("unknown annotation category or response mode")
        for name in ("question", "reference_answer"):
            _text(row[name])
        normalized = " ".join(re.findall(r"\w+", row["question"].casefold()))
        if row["id"] in seen or normalized in questions:
            raise ContractError("duplicate annotation identity or question")
        seen.add(row["id"])
        questions.add(normalized)
        for name in ("required_claims", "acceptable_alternatives"):
            values = row[name]
            if (
                not isinstance(values, list)
                or len(values) > 16
                or (name == "required_claims" and not values)
            ):
                raise ContractError("invalid annotation claim list")
            for value in values:
                _text(value)
        abstain = row["response_mode"] in {"abstain", "clarify"}
        if type(row["should_abstain"]) is not bool or row["should_abstain"] != abstain:
            raise ContractError("annotation abstention label conflicts with response mode")
        temporal = _object(row["temporal"], {"mode", "commits", "as_of", "known_at_policy"})
        if (
            temporal["mode"] not in {"snapshot", "compare", "unspecified"}
            or temporal["known_at_policy"] != "after_corpus_publication"
        ):
            raise ContractError("unsupported annotation temporal policy")
        commits = temporal["commits"]
        if (
            not isinstance(commits, list)
            or not 1 <= len(commits) <= 2
            or len(set(commits)) != len(commits)
        ):
            raise ContractError("invalid annotation commit selection")
        if temporal["mode"] == "snapshot":
            if len(commits) != 1:
                raise ContractError("snapshot question must select one commit")
            parse_timestamp(temporal["as_of"])
        elif temporal["as_of"] is not None:
            raise ContractError("comparison/clarification must not invent a single as-of cutoff")
        if temporal["mode"] == "compare" and len(commits) != 2:
            raise ContractError("comparison question requires two snapshots")
        evidence = row["evidence"]
        if not isinstance(evidence, list) or not 1 <= len(evidence) <= 8:
            raise ContractError("invalid annotation evidence count")
        locations = set()
        for item in evidence:
            _object(item, EVIDENCE_FIELDS)
            key = (item["commit"], item["path"])
            if key not in sources or item["commit"] not in commits:
                raise ContractError("annotation evidence is outside the pinned scope")
            source = sources[key]
            if source["role"] == "compliance-only":
                raise ContractError("compliance records cannot be answer evidence")
            for name in ("source_sha256", "span_sha256"):
                _digest(item[name])
            if item["source_sha256"] != source["sha256"]:
                raise ContractError("annotation source fingerprint drift")
            start, end = item["start_line"], item["end_line"]
            if (
                type(start) is not int
                or type(end) is not int
                or not 1 <= start <= end
                or end - start > 100
            ):
                raise ContractError("invalid annotation evidence line range")
            selection = source.get("selected_span")
            if selection and not selection["start_line"] <= start <= end <= selection["end_line"]:
                raise ContractError("annotation evidence exceeds selected source span")
            expected_url = f"https://github.com/psf/requests/blob/{item['commit']}/{item['path']}#L{start}-L{end}"
            if item["url"] != expected_url:
                raise ContractError("annotation source URL does not match its pinned location")
            expected_role = "scope_context" if abstain else "support"
            if (
                item["role"] != expected_role
                or type(item["grade"]) is not int
                or item["grade"] != (0 if abstain else 2)
            ):
                raise ContractError("scope context must not become positive relevance evidence")
            location = (*key, start, end)
            if location in locations:
                raise ContractError("duplicate annotation evidence location")
            locations.add(location)
            if source_root is not None:
                raw = _read(_local_path(source_root, f"{item['commit']}/{item['path']}"), 65536)
                if hashlib.sha256(raw).hexdigest() != source["sha256"]:
                    raise ContractError("retained annotation source fingerprint drift")
                lines = raw.decode("utf-8").splitlines(keepends=True)
                if (
                    end > len(lines)
                    or hashlib.sha256("".join(lines[start - 1 : end]).encode("utf-8")).hexdigest()
                    != item["span_sha256"]
                ):
                    raise ContractError("annotation evidence span does not resolve")
        if {e["commit"] for e in evidence} != set(commits):
            raise ContractError("each selected annotation snapshot needs evidence")
        annotation = _object(row["annotation"], {"author", "basis", "independent_review"})
        _text(annotation["author"], 128)
        if annotation["basis"] != "manual_source_review" or annotation[
            "independent_review"
        ] not in {"pending", "accepted", "disputed", "not_sampled"}:
            raise ContractError("invalid annotation review provenance")


def validate_partition(dev: list[dict[str, Any]], heldout: list[dict[str, Any]]) -> None:
    if {r["id"] for r in dev} & {r["id"] for r in heldout}:
        raise ContractError("annotation IDs leak across splits")
    if {r["family"] for r in dev} & {r["family"] for r in heldout}:
        raise ContractError("behavior/revision families leak across splits")

    def normalize(question: str) -> str:
        return " ".join(re.findall(r"\w+", question.casefold()))

    if {normalize(r["question"]) for r in dev} & {normalize(r["question"]) for r in heldout}:
        raise ContractError("duplicate questions leak across splits")


def load_split(
    protocol_path: Path,
    root: Path,
    split: str = "dev",
    *,
    allow_heldout: bool = False,
    verify_sources: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if split == "test" and (not allow_heldout or os.getenv("CI", "").casefold() in {"1", "true"}):
        raise ChronoRAGError(
            ErrorCode.UNSUPPORTED,
            "held-out labels require explicit annotation/evaluation access outside routine CI",
        )
    try:
        protocol = _json(_read(protocol_path, 262144))
        if (
            not isinstance(protocol, dict)
            or protocol.get("kind") != "codeatlas_annotation_protocol"
            or protocol.get("schema_version") != 1
        ):
            raise ContractError("invalid annotation protocol")
        if split not in {"dev", "test"}:
            raise ContractError("unsupported annotation split")
        scope_raw = _read(_local_path(root, protocol["scope_path"]), 262144)
        scope = _json(scope_raw)
        canonical_scope = json.dumps(scope, sort_keys=True, separators=(",", ":")).encode("utf-8")
        if (
            protocol.get("scope_fingerprint_policy") != "canonical-json-v1"
            or hashlib.sha256(canonical_scope).hexdigest() != protocol["scope_sha256"]
        ):
            raise ContractError("annotation scope manifest fingerprint drift")
        selected = protocol["splits"][split]
        raw = _read(_local_path(root, selected["path"]), 2_097_152)
        if hashlib.sha256(raw).hexdigest() != selected["sha256"]:
            raise ContractError("annotation split fingerprint drift")
        rows = [_json(line) for line in raw.splitlines() if line.strip()]
        validate_rows(
            rows,
            scope,
            split,
            _local_path(root, protocol["source_root"]) if verify_sources else None,
        )
        if len(rows) != selected["count"] or [r["id"] for r in rows] != selected["ids"]:
            raise ContractError("annotation split membership drift")
        if dict(Counter(r["category"] for r in rows)) != selected["categories"]:
            raise ContractError("annotation category counts drift")
        families = {f["id"]: f for f in protocol["families"]}
        for row in rows:
            if row["family"] not in families or families[row["family"]]["split"] != split:
                raise ContractError("annotation family split drift")
        return protocol, rows
    except ChronoRAGError:
        raise
    except (ValueError, TypeError, KeyError, AttributeError, UnicodeError, RecursionError) as error:
        raise ContractError("invalid annotation input") from error


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--protocol", type=Path, default=Path("experiments/configs/requests-annotations-v1.json")
    )
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--allow-heldout", action="store_true")
    parser.add_argument("--verify-sources", action="store_true")
    args = parser.parse_args()
    try:
        protocol, rows = load_split(
            args.protocol,
            args.root,
            args.split,
            allow_heldout=args.allow_heldout,
            verify_sources=args.verify_sources,
        )
    except ChronoRAGError as error:
        print(json.dumps({"code": error.code.value, "error": str(error)}), file=sys.stderr)
        raise SystemExit(2) from None
    print(
        json.dumps(
            {
                "schema_version": 1,
                "dataset": protocol["dataset"],
                "split": args.split,
                "rows": len(rows),
                "categories": dict(Counter(r["category"] for r in rows)),
                "source_spans_verified": args.verify_sources,
                "review_status": protocol["review"]["status"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
