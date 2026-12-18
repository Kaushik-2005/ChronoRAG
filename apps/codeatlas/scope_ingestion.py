"""Publish a preflighted scope through existing ledger and HydraDB adapters."""

import asyncio
import json
import re
import uuid
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from chronorag.adapters.sqlite_sources import SQLiteSources
from chronorag.config import Settings
from chronorag.contracts.budgets import BudgetTracker, ExecutionBudget
from chronorag.contracts.identity import normalized_text, revision_id, source_id
from chronorag.contracts.models import SourceDocument, SourceRef, SourceRevision, WriteState
from chronorag.contracts.temporal import Validity, parse_timestamp, timestamp
from chronorag.errors import ChronoRAGError, ContractError, ErrorCode
from chronorag.ingestion.pipeline import IngestionPipeline, IngestionProjection

from .analysis import VERSION
from .extraction import CodeExtractor
from .scope import POLICY, ModelTokenCounter, ScopePlan, prepare, read_bytes, sha256, source_lines


def budget() -> BudgetTracker:
    return BudgetTracker(
        ExecutionBudget(timeout_seconds=60, max_calls=64, max_candidates=2000, max_tokens=20000)
    )


def save(directory: Path, catalog: dict[str, Any]) -> None:
    temporary = directory / (".catalog-" + uuid.uuid4().hex + ".tmp")
    try:
        temporary.write_text(json.dumps(catalog, sort_keys=True, indent=2), encoding="utf-8")
        temporary.replace(directory / "catalog.json")
    finally:
        temporary.unlink(missing_ok=True)


def plan_summary(plan: ScopePlan) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "kind": "codeatlas_scope_preflight",
        "original_revisions": len(plan.originals),
        "derived_revisions": len(plan.passages),
        "passages_per_snapshot": {
            commit: sum(p.original.commit == commit for p in plan.passages)
            for commit in dict.fromkeys(o.commit for o in plan.originals)
        },
        "facts": sum(len(o.analysis.observations) for o in plan.originals),
        "diagnostics": [
            dict(commit=o.commit, path=o.path, **asdict(n))
            for o in plan.originals
            for n in o.analysis.notices
        ],
        "policy": POLICY,
        "coverage": "selected module imports and declarations; diagnostics identify exclusions",
    }


async def preflight(config_path: Path, model_cache: Path) -> ScopePlan:
    # Drain the bounded worker before propagating cancellation, as with local embeddings.
    task = asyncio.create_task(
        asyncio.to_thread(lambda: prepare(config_path, ModelTokenCounter(model_cache)))
    )
    try:
        async with asyncio.timeout(300):
            return await asyncio.shield(task)
    except (asyncio.CancelledError, TimeoutError):
        try:
            await task
        finally:
            raise


async def verify_completed(
    plan: ScopePlan, ledger: SQLiteSources, directory: Path, catalog: dict[str, Any]
) -> None:
    """Verify a completed owned run locally; do not replay historical graph writes."""
    latest = plan.originals[-1].commit
    expected = {
        source_id(catalog["collection"], p.locator(plan.repository_id)): revision_id(
            source_id(catalog["collection"], p.locator(plan.repository_id)), latest, p.raw
        )
        for p in plan.passages
        if p.original.commit == latest
    }
    current = {
        p.revision.source_id: p.revision.revision_id
        for p in await ledger.current(catalog["collection"])
    }
    history = await ledger.snapshot(catalog["collection"], known_at=datetime.now(UTC), history=True)
    if current != expected or history.uncertain or len(history.revisions) != len(plan.passages):
        raise ContractError(
            "completed scope ledger changed; inspect it before starting another run"
        )
    expected_originals = set()
    for original in plan.originals:
        sid = source_id(
            catalog["collection"], f"codeatlas:{plan.repository_id}:{original.path}:original"
        )
        rid = revision_id(sid, original.commit, original.raw)
        expected_originals.add(rid)
        record = catalog["originals"][rid]
        data = dict(record["revision"])
        data["recorded_at"] = parse_timestamp(data["recorded_at"])
        revision = SourceRevision(**data)
        if (
            record["retained"] != sha256(original.raw) + ".txt"
            or record["path"] != original.path
            or record["sha256"] != sha256(original.raw)
            or revision.revision_id != rid
            or revision.source_id != sid
            or read_bytes(directory / record["retained"], 65536) != original.raw
            or await ledger.original(revision, budget()) != original.raw
        ):
            raise ContractError("completed scope original cannot be verified")
    if set(catalog["originals"]) != expected_originals:
        raise ContractError("completed scope original membership differs")
    expected_passages = {
        revision_id(
            source_id(catalog["collection"], p.locator(plan.repository_id)),
            p.original.commit,
            p.raw,
        ): p
        for p in plan.passages
    }
    if set(catalog["sources"]) != set(expected_passages):
        raise ContractError("completed scope passage membership differs")
    for published in history.revisions:
        prepared = published.prepared
        passage = expected_passages[prepared.revision.revision_id]
        if await ledger.original(prepared.revision, budget()) != passage.raw:
            raise ContractError("completed derived source differs from the immutable plan")
        for chunk in prepared.chunks:
            await resolve_citation(
                ledger, directory, catalog, chunk.source, "verification", chunk.text
            )


async def publish(
    plan: ScopePlan,
    settings: Settings,
    directory: Path,
    *,
    projection: IngestionProjection | None = None,
) -> dict[str, Any]:
    descriptors = [p.provenance() for p in plan.passages]
    plan_hash = sha256(
        json.dumps(
            {
                "passages": descriptors,
                "extraction": VERSION,
                "validity": [
                    (o.commit, timestamp(o.start), timestamp(o.until) if o.until else None)
                    for o in plan.originals
                ],
            },
            sort_keys=True,
        ).encode()
    )
    owner = {
        "collection": settings.collection,
        "ledger": str(settings.ledger.resolve()),
        "plan_sha256": plan_hash,
        "scope_sha256": plan.scope_sha256,
        "policy": POLICY,
        "repository_url": plan.repository_url,
        "backend_uri": settings.hydradb_uri,
    }
    if directory.exists():
        catalog = json.loads(read_bytes(directory / "catalog.json", 8_388_608))
        if (
            catalog.get("kind") != "codeatlas_scope_catalog"
            or catalog.get("owner") != owner
            or (
                not settings.ledger.is_file()
                and (
                    catalog["originals"] or catalog["sources"] or catalog["publication_checkpoints"]
                )
            )
        ):
            raise ContractError("scope catalog ownership or immutable plan differs")
    else:
        if settings.ledger.exists():
            raise ContractError("a new scope run requires a fresh exclusively owned ledger")
        directory.mkdir(parents=True, exist_ok=False)
        catalog = {
            "schema_version": 1,
            "kind": "codeatlas_scope_catalog",
            "owner": owner,
            "collection": settings.collection,
            "repository_id": plan.repository_id,
            "originals": {},
            "sources": {},
            "publication_checkpoints": {},
            "facts": [
                dict(commit=o.commit, path=o.path, **asdict(f))
                for o in plan.originals
                for f in o.analysis.observations
            ],
            "diagnostics": plan_summary(plan)["diagnostics"],
        }
    ledger = SQLiteSources(settings.ledger)
    if catalog.get("state") == "complete":
        async with asyncio.timeout(300):
            await verify_completed(plan, ledger, directory, catalog)
        return {
            **plan_summary(plan),
            "kind": "codeatlas_scope_ingestion",
            "state": "complete",
            "duplicate": True,
            "collection": settings.collection,
            "publication_checkpoints": catalog["publication_checkpoints"],
        }
    catalog["state"] = "partial"
    save(directory, catalog)
    actual = projection
    owned = None
    extractor = CodeExtractor(plan.repository_id, version=VERSION)
    try:
        from chronorag.adapters.selfgraph_ingestion import (
            SelfGraphChunker,
            SelfGraphHydraDBProjection,
        )

        # Initialize the locally owned schema before contacting the backend.
        await ledger.current(settings.collection)

        if actual is None:
            if not settings.hydradb_uri or not settings.token:
                raise ContractError("scoped ingestion requires HydraDB URI and token")
            owned = SelfGraphHydraDBProjection(
                uri=settings.hydradb_uri,
                token=settings.token,
                collection=settings.collection,
                canonical_time_filters=True,
            )
            actual = owned
            await owned.initialize(budget())
        pipeline = IngestionPipeline(
            ledger, SelfGraphChunker(), extractor, actual, extraction_version=VERSION
        )
        previous: set[str] = set()
        async with asyncio.timeout(300):
            for commit in dict.fromkeys(o.commit for o in plan.originals):
                phase_passages = tuple(p for p in plan.passages if p.original.commit == commit)
                current = {
                    source_id(settings.collection, p.locator(plan.repository_id))
                    for p in phase_passages
                }
                if commit in catalog["publication_checkpoints"]:
                    previous = current
                    continue
                for original in (o for o in plan.originals if o.commit == commit):
                    locator = f"codeatlas:{plan.repository_id}:{original.path}:original"
                    retained = await ledger.retain(
                        SourceDocument(
                            settings.collection, locator, commit, original.raw, "text/plain"
                        ),
                        budget(),
                    )
                    metadata = asdict(retained)
                    metadata["recorded_at"] = timestamp(retained.recorded_at)
                    filename = sha256(original.raw) + ".txt"
                    target = directory / filename
                    if target.exists():
                        if read_bytes(target, 65536) != original.raw:
                            raise ContractError("retained original file changed")
                    else:
                        target.write_bytes(original.raw)
                    catalog["originals"][retained.revision_id] = {
                        "revision": metadata,
                        "path": original.path,
                        "sha256": sha256(original.raw),
                        "retained": filename,
                        "compliance_only": original.compliance,
                    }
                published_now = {
                    p.revision.source_id: p.revision.revision_id
                    for p in await ledger.current(settings.collection)
                }
                for passage in phase_passages:
                    locator = passage.locator(plan.repository_id)
                    sid = source_id(settings.collection, locator)
                    rid = revision_id(sid, commit, passage.raw)
                    current.add(sid)
                    receipt = await ledger.receipt(rid)
                    if (
                        published_now.get(sid) == rid
                        and receipt is not None
                        and receipt.ready_to_publish
                        and catalog["sources"].get(rid, {}).get("status") == "published"
                    ):
                        continue
                    original_locator = (
                        f"codeatlas:{plan.repository_id}:{passage.original.path}:original"
                    )
                    original_sid = source_id(settings.collection, original_locator)
                    original_rid = revision_id(original_sid, commit, passage.original.raw)
                    catalog["sources"][rid] = {
                        **passage.provenance(),
                        "locator": locator,
                        "original_revision_id": original_rid,
                        "status": "pending",
                    }
                    save(directory, catalog)
                    extractor.facts = tuple(o.relation for o in passage.observations)
                    extractor.validity = Validity(
                        passage.original.start,
                        passage.original.until,
                        "explicit selected repository snapshot interval; not deployment time",
                    )
                    if receipt is not None and not receipt.ready_to_publish:
                        receipt = await pipeline.reconcile(rid, budget())
                    else:
                        receipt = await pipeline.ingest(
                            SourceDocument(
                                settings.collection, locator, commit, passage.raw, "text/plain"
                            ),
                            budget(),
                        )
                    catalog["sources"][rid]["status"] = (
                        "published" if receipt.ready_to_publish else "uncertain"
                    )
                    save(directory, catalog)
                    if not receipt.ready_to_publish:
                        raise ChronoRAGError(
                            ErrorCode.PARTIAL_WRITE,
                            "scoped passage publication is incomplete; "
                            "rerun the identical owned plan to reconcile",
                        )
                for removed in sorted(previous - current):
                    outcome = await pipeline.delete(settings.collection, removed, budget())
                    if outcome.state is not WriteState.COMPLETE:
                        raise ChronoRAGError(
                            ErrorCode.PARTIAL_WRITE, "scoped passage retirement is incomplete"
                        )
                previous = current
                catalog["publication_checkpoints"].setdefault(commit, timestamp(datetime.now(UTC)))
                save(directory, catalog)
        await verify_completed(plan, ledger, directory, {**catalog, "state": "complete"})
        catalog["state"] = "complete"
        save(directory, catalog)
        return {
            **plan_summary(plan),
            "kind": "codeatlas_scope_ingestion",
            "state": "complete",
            "collection": settings.collection,
            "publication_checkpoints": catalog["publication_checkpoints"],
        }
    finally:
        # SQLiteSources closes each connection within its operation; no close API.
        if owned is not None:
            await owned.close()


async def resolve_citation(
    ledger: SQLiteSources,
    directory: Path,
    catalog: dict[str, Any],
    reference: SourceRef,
    evidence_id: str,
    quote: str,
) -> dict[str, Any]:
    if not quote.strip():
        raise ContractError("scope citation quote must not be empty")
    if catalog.get("state") != "complete" or reference.collection != catalog["collection"]:
        raise ContractError("scope citation collection or publication state differs")
    item = catalog["sources"][reference.revision_id]
    record = catalog["originals"][item["original_revision_id"]]
    if re.fullmatch(r"[0-9a-f]{64}\.txt", record["retained"]) is None:
        raise ContractError("invalid retained original filename")
    raw = read_bytes(directory / record["retained"], 65536)
    revision_data = dict(record["revision"])
    revision_data["recorded_at"] = parse_timestamp(revision_data["recorded_at"])
    original_revision = SourceRevision(**revision_data)
    rid, commit, path = catalog["repository_id"], item["commit"], item["path"]
    original_locator = f"codeatlas:{rid}:{path}:original"
    prepared = await ledger.prepared(reference.revision_id)
    chunk = await ledger.resolve(reference, budget())
    first, last = item["start_byte"], item["end_byte"]
    span = raw[first:last]
    if (
        prepared is None
        or item["status"] != "published"
        or prepared.revision.upstream_revision != commit
        or prepared.revision.source_id != source_id(reference.collection, item["locator"])
        or item["locator"] != f"codeatlas:{rid}:{path}:{commit}:passage:{item['slot']}"
        or original_revision.source_id != source_id(reference.collection, original_locator)
        or original_revision.upstream_revision != commit
        or original_revision.revision_id != revision_id(original_revision.source_id, commit, raw)
        or await ledger.original(original_revision, budget()) != raw
        or record["path"] != path
        or sha256(raw) != record["sha256"]
        or sha256(raw) != item["original_sha256"]
        or sha256(span) != item["span_sha256"]
        or raw.decode()[item["start_char"] : item["end_char"]].encode() != span
        or "".join(source_lines(raw.decode())[item["first_line"] - 1 : item["last_line"]]).encode()
        != span
        or await ledger.original(prepared.revision, budget()) != span
        or normalized_text(span.decode()) != prepared.text
        or quote not in chunk.text
    ):
        raise ContractError("scope citation cannot be verified against its original")
    return {
        "evidence_id": evidence_id,
        "commit": commit,
        "path": path,
        "source_url": (directory / record["retained"]).resolve().as_uri(),
        "upstream_url": (
            f"{catalog['owner']['repository_url']}/blob/{commit}/{path}"
            f"#L{item['first_line']}-L{item['last_line']}"
        ),
        "quote": quote,
        "original_enclosing_quote": span.decode(),
        "original_sha256": item["original_sha256"],
        "first_line": item["first_line"],
        "last_line": item["last_line"],
        "start_byte": first,
        "end_byte": last,
        "normalized_chunk_start": chunk.start,
        "normalized_chunk_end": chunk.end,
        "coordinate_policy": item["coordinate_policy"],
        "relationship_origins": sorted(
            {
                fact["relation"]["origin"]
                for fact in catalog["facts"]
                if fact["commit"] == commit
                and fact["path"] == path
                and item["first_line"]
                <= fact["start_line"]
                <= fact["end_line"]
                <= item["last_line"]
            }
        ),
    }
