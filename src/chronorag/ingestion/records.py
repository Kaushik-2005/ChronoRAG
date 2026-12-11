"""Durable ingestion payloads. These are local ledger records, not SDK models."""

import json
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any

from chronorag.contracts.models import (
    Assertion,
    Chunk,
    Entity,
    ExtractionResult,
    ExtractionWarning,
    SourceRef,
    SourceRevision,
)
from chronorag.contracts.temporal import Validity, parse_timestamp, timestamp


@dataclass(frozen=True, slots=True)
class PreparedRevision:
    revision: SourceRevision
    text: str
    chunks: tuple[Chunk, ...]
    extraction: ExtractionResult
    pipeline_version: str
    embedding_model: str | None = None
    vectors: tuple[tuple[float, ...], ...] = ()


def encode_prepared(record: PreparedRevision) -> str:
    def default(value: object) -> str:
        if isinstance(value, datetime):
            return timestamp(value)
        raise TypeError("unsupported ledger value")

    return json.dumps(asdict(record), default=default, ensure_ascii=False, allow_nan=False)


def decode_prepared(payload: str) -> PreparedRevision:
    # Only the local version-1 ledger writes this representation. Domain constructors
    # validate IDs, collection scope, times and spans when loading it.
    data: dict[str, Any] = json.loads(payload)
    revision = data["revision"]
    revision["recorded_at"] = parse_timestamp(revision["recorded_at"])
    chunks = tuple(Chunk(SourceRef(**chunk.pop("source")), **chunk) for chunk in data["chunks"])
    extraction = data["extraction"]
    assertions = []
    for item in extraction["assertions"]:
        validity = item.pop("validity")
        for field in ("start", "end"):
            validity[field] = parse_timestamp(validity[field]) if validity[field] else None
        item["recorded_at"] = parse_timestamp(item["recorded_at"])
        if item["recorded_until"]:
            item["recorded_until"] = parse_timestamp(item["recorded_until"])
        sources = tuple(SourceRef(**source) for source in item.pop("sources"))
        assertions.append(Assertion(sources=sources, validity=Validity(**validity), **item))
    return PreparedRevision(
        SourceRevision(**revision),
        data["text"],
        chunks,
        ExtractionResult(
            tuple(Entity(**entity) for entity in extraction["entities"]),
            tuple(assertions),
            tuple(
                ExtractionWarning(warning["code"], SourceRef(**warning["source"]))
                for warning in extraction["warnings"]
            ),
        ),
        data["pipeline_version"],
        data["embedding_model"],
        tuple(tuple(row) for row in data["vectors"]),
    )
