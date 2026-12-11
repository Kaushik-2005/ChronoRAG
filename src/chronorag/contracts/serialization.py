"""Strict version-1 retrieval-result JSON boundary. Other records have no wire codec yet."""

import json
from typing import cast

from chronorag.contracts import SCHEMA_VERSION
from chronorag.contracts.models import (
    Diagnostic,
    Evidence,
    Path,
    ResultState,
    RetrievalResult,
    SourceRef,
    Strategy,
)
from chronorag.contracts.temporal import Validity, parse_timestamp, timestamp
from chronorag.errors import ContractError, ErrorCode


def _object(value: object, keys: set[str]) -> dict[str, object]:
    if not isinstance(value, dict) or set(value) != keys:
        raise ContractError("object fields do not match schema version 1")
    return cast(dict[str, object], value)


def _text(value: object) -> str:
    if not isinstance(value, str):
        raise ContractError("expected string")
    return value


def _integer(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ContractError("expected integer")
    return value


def _boolean(value: object) -> bool:
    if not isinstance(value, bool):
        raise ContractError("expected boolean")
    return value


def _check_size(encoded: str) -> None:
    try:
        if len(encoded) > 1_048_576 or len(encoded.encode("utf-8")) > 1_048_576:
            raise ContractError("result exceeds 1 MiB wire limit")
    except UnicodeEncodeError as exc:
        raise ContractError("JSON text must be valid UTF-8") from exc


def _array(value: object) -> list[object]:
    if not isinstance(value, list):
        raise ContractError("expected array")
    return cast(list[object], value)


def _pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ContractError("duplicate JSON key")
        result[key] = value
    return result


def _constant(value: str) -> None:
    raise ContractError("non-finite JSON number")


def _encode_evidence(item: Evidence) -> dict[str, object]:
    return {
        "id": item.id,
        "source": {
            "collection": item.source.collection,
            "source_id": item.source.source_id,
            "revision_id": item.source.revision_id,
            "chunk_id": item.source.chunk_id,
        },
        "text": item.text,
        "strategy": item.strategy.value,
        "rank": item.rank,
        "validity": {
            "start": timestamp(item.validity.start) if item.validity.start is not None else None,
            "end": timestamp(item.validity.end) if item.validity.end is not None else None,
            "original_expression": item.validity.original_expression,
        },
        "recorded_at": timestamp(item.recorded_at),
        "recorded_until": (
            timestamp(item.recorded_until) if item.recorded_until is not None else None
        ),
        "score": item.score,
        "path": (
            {"entity_ids": item.path.entity_ids, "assertion_ids": item.path.assertion_ids}
            if item.path is not None
            else None
        ),
    }


def _decode_evidence(value: object) -> Evidence:
    obj = _object(
        value,
        {
            "id",
            "source",
            "text",
            "strategy",
            "rank",
            "validity",
            "recorded_at",
            "recorded_until",
            "score",
            "path",
        },
    )
    source = _object(obj["source"], {"collection", "source_id", "revision_id", "chunk_id"})
    validity = _object(obj["validity"], {"start", "end", "original_expression"})
    expression = validity["original_expression"]
    interval = Validity(
        start=parse_timestamp(_text(validity["start"])) if validity["start"] is not None else None,
        end=parse_timestamp(_text(validity["end"])) if validity["end"] is not None else None,
        original_expression=_text(expression) if expression is not None else None,
    )
    path = None
    if obj["path"] is not None:
        path_obj = _object(obj["path"], {"entity_ids", "assertion_ids"})
        path = Path(
            tuple(_text(item) for item in _array(path_obj["entity_ids"])),
            tuple(_text(item) for item in _array(path_obj["assertion_ids"])),
        )
    score = obj["score"]
    if score is not None and (type(score) not in (int, float)):
        raise ContractError("score must be a number or null")
    return Evidence(
        id=_text(obj["id"]),
        source=SourceRef(**{key: _text(value) for key, value in source.items()}),
        text=_text(obj["text"]),
        strategy=Strategy(_text(obj["strategy"])),
        rank=_integer(obj["rank"]),
        validity=interval,
        recorded_at=parse_timestamp(_text(obj["recorded_at"])),
        recorded_until=(
            parse_timestamp(_text(obj["recorded_until"]))
            if obj["recorded_until"] is not None
            else None
        ),
        score=cast(float | None, score),
        path=path,
    )


def dump_result(result: RetrievalResult) -> str:
    """Return deterministic UTF-8-compatible JSON. This includes source text, not safe logs."""
    payload = {
        "schema_version": SCHEMA_VERSION,
        "kind": "retrieval_result",
        "query_id": result.query_id,
        "collection": result.collection,
        "state": result.state.value,
        "evidence": [_encode_evidence(item) for item in result.evidence],
        "diagnostics": [
            {"code": item.code.value, "component": item.component, "retryable": item.retryable}
            for item in result.diagnostics
        ],
    }
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    _check_size(encoded)
    return encoded


def load_result(encoded: str) -> RetrievalResult:
    """Reject unknown fields, duplicate keys, bad types, versions and invalid domain values."""
    if not isinstance(encoded, str):
        raise ContractError("result must be JSON text no larger than 1 MiB")
    _check_size(encoded)
    try:
        payload: object = json.loads(encoded, object_pairs_hook=_pairs, parse_constant=_constant)
        obj = _object(
            payload,
            {
                "schema_version",
                "kind",
                "query_id",
                "collection",
                "state",
                "evidence",
                "diagnostics",
            },
        )
        if _integer(obj["schema_version"]) != SCHEMA_VERSION or obj["kind"] != "retrieval_result":
            raise ContractError("unsupported schema version or record kind")
        diagnostics = []
        for value in _array(obj["diagnostics"]):
            item = _object(value, {"code", "component", "retryable"})
            diagnostics.append(
                Diagnostic(
                    ErrorCode(_text(item["code"])),
                    _text(item["component"]),
                    _boolean(item["retryable"]),
                )
            )
        return RetrievalResult(
            query_id=_text(obj["query_id"]),
            collection=_text(obj["collection"]),
            state=ResultState(_text(obj["state"])),
            evidence=tuple(_decode_evidence(item) for item in _array(obj["evidence"])),
            diagnostics=tuple(diagnostics),
        )
    except (ValueError, TypeError, RecursionError, OverflowError) as exc:
        if isinstance(exc, ContractError):
            raise
        raise ContractError("invalid retrieval result JSON") from exc
