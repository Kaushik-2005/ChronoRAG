"""Compose versioned repository data with the existing ChronoRAG application."""

import asyncio
import hashlib
import json
import re
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from chronorag.adapters.json_traces import JsonTraceStore
from chronorag.app import Application
from chronorag.config import Settings
from chronorag.contracts.budgets import BudgetTracker, ExecutionBudget
from chronorag.contracts.identity import normalized_text, source_id
from chronorag.contracts.models import Query, SourceDocument, Strategy, WriteState
from chronorag.contracts.serialization import dump_result
from chronorag.contracts.temporal import TemporalQuery, Validity, parse_timestamp
from chronorag.errors import ChronoRAGError, ContractError, ErrorCode
from chronorag.observability.traces import ExecutionTrace

from .extraction import VERSION, CodeExtractor, Relation, identity, relations
from .repository import snapshot


@dataclass(frozen=True)
class Revision:
    commit: str
    start: datetime


@dataclass(frozen=True)
class Manifest:
    repository: Path
    repository_id: str
    paths: tuple[str, ...]
    revisions: tuple[Revision, ...]
    declarations: tuple[tuple[str, Relation], ...]


def load_manifest(path: Path) -> Manifest:
    try:
        with path.open("rb") as stream:
            raw = stream.read(65537)
        if len(raw) > 65536:
            raise ContractError("CodeAtlas manifest exceeds 64 KiB")
        data = json.loads(raw)
        if (
            set(data)
            != {
                "schema_version",
                "repository",
                "repository_id",
                "paths",
                "revisions",
                "declarations",
            }
            or data["schema_version"] != 1
        ):
            raise ContractError("invalid CodeAtlas manifest fields")
        rid = data["repository_id"]
        if not isinstance(rid, str) or re.fullmatch(r"[a-z0-9_-]{1,48}", rid) is None:
            raise ContractError("invalid repository identity")
        paths = tuple(data["paths"])
        if not isinstance(data["paths"], list) or any(not isinstance(p, str) for p in paths):
            raise ContractError("selected paths must be a JSON string array")
        if any(set(r) != {"commit", "valid_from"} for r in data["revisions"]):
            raise ContractError("invalid snapshot revision fields")
        revisions = tuple(
            Revision(r["commit"], parse_timestamp(r["valid_from"])) for r in data["revisions"]
        )
        if len(paths) * len(revisions) > 96:
            raise ContractError("CodeAtlas snapshots exceed 96 retained source revisions")
        if (
            not 1 <= len(revisions) <= 4
            or len({r.commit for r in revisions}) != len(revisions)
            or any(a.start >= b.start for a, b in zip(revisions, revisions[1:], strict=False))
        ):
            raise ContractError("select one through four ordered, distinct snapshot revisions")
        declarations = []
        for item in data["declarations"]:
            if (
                set(item) != {"source", "subject", "predicate", "object"}
                or item["source"] not in paths
                or item["predicate"] not in {"EXPLAINS", "TRACKS", "IMPLEMENTS"}
            ):
                raise ContractError("invalid declared issue, pull request or decision link")
            if any(
                not isinstance(item[k], str) or not item[k].strip() or len(item[k]) > 256
                for k in item
            ):
                raise ContractError("invalid declaration text")
            declarations.append(
                (
                    item["source"],
                    Relation(item["subject"], item["predicate"], item["object"], "declared"),
                )
            )
        if len(declarations) > 64:
            raise ContractError("too many declared links")
        return Manifest(
            (path.resolve().parent / data["repository"]).resolve(),
            rid,
            paths,
            revisions,
            tuple(declarations),
        )
    except ContractError:
        raise
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
        raise ContractError("invalid CodeAtlas manifest") from error


def limits() -> ExecutionBudget:
    return ExecutionBudget(timeout_seconds=60, max_calls=64, max_candidates=2000, max_tokens=20000)


async def ingest(manifest: Manifest, settings: Settings, directory: Path) -> dict[str, Any]:
    if settings.ledger.exists() or directory.exists():
        raise ContractError("CodeAtlas demo ingestion requires a fresh ledger and catalog")
    # Read and parse every selected revision before any database mutation.
    snapshots = [
        await snapshot(manifest.repository, r.commit, manifest.paths) for r in manifest.revisions
    ]
    if not set(manifest.paths) <= {p for files in snapshots for p in files}:
        raise ContractError("a selected path is absent from all pinned snapshots")
    prepared = []
    for files in snapshots:
        texts = {p: b.decode("utf-8", errors="strict") for p, b in files.items()}
        prepared.append(
            {
                p: relations(p, text, set(files))
                + tuple(f for source, f in manifest.declarations if source == p)
                for p, text in texts.items()
            }
        )
    extractor = CodeExtractor(manifest.repository_id)
    app = Application(settings, extractor=extractor, extraction_version=VERSION)
    directory.mkdir(parents=True, exist_ok=False)
    catalog: dict[str, Any] = {
        "schema_version": 1,
        "state": "partial",
        "repository_id": manifest.repository_id,
        "collection": settings.collection,
        "sources": {},
        "facts": [],
    }
    previous: set[str] = set()
    try:
        async with asyncio.timeout(300):
            for index, revision in enumerate(manifest.revisions):
                files = snapshots[index]
                extractor.validity = Validity(
                    revision.start,
                    manifest.revisions[index + 1].start
                    if index + 1 < len(manifest.revisions)
                    else None,
                    "selected repository snapshot interval; not runtime deployment time",
                )
                for path, original in sorted(files.items()):
                    extractor.facts = prepared[index][path]
                    locator = f"codeatlas:{manifest.repository_id}:{path}"
                    receipt = await app.ingest_document(
                        SourceDocument(
                            settings.collection, locator, revision.commit, original, "text/plain"
                        ),
                        BudgetTracker(limits()),
                    )
                    if not receipt.ready_to_publish:
                        raise ChronoRAGError(
                            ErrorCode.PARTIAL_WRITE, "CodeAtlas source publication is incomplete"
                        )
                    retained = directory / (hashlib.sha256(original).hexdigest() + ".txt")
                    retained.write_bytes(original)
                    catalog["sources"][receipt.revision.revision_id] = {
                        "commit": revision.commit,
                        "path": path,
                        "retained": retained.name,
                        "sha256": hashlib.sha256(original).hexdigest(),
                    }
                    catalog["facts"].extend(
                        {
                            "revision": revision.commit,
                            "source": path,
                            "subject": f.left,
                            "predicate": f.predicate,
                            "object": f.right,
                            "origin": f.origin,
                        }
                        for f in extractor.facts
                    )
                for removed in sorted(previous - set(files)):
                    outcome = await app.remove_source(
                        source_id(
                            settings.collection, f"codeatlas:{manifest.repository_id}:{removed}"
                        ),
                        BudgetTracker(limits()),
                    )
                    if outcome.state is not WriteState.COMPLETE:
                        raise ChronoRAGError(
                            ErrorCode.PARTIAL_WRITE, "CodeAtlas source retirement is incomplete"
                        )
                previous = set(files)
        catalog["state"] = "complete"
    finally:
        (directory / "catalog.json").write_text(
            json.dumps(catalog, sort_keys=True, indent=2), encoding="utf-8"
        )
        await app.close()
    return {
        "schema_version": 1,
        "kind": "codeatlas_ingestion",
        "collection": settings.collection,
        "revisions": [r.commit for r in manifest.revisions],
        "sources": len(catalog["sources"]),
    }


async def question(
    settings: Settings, directory: Path, start: str, end: str, as_of: datetime | None = None
) -> dict[str, Any]:
    with (directory / "catalog.json").open("rb") as stream:
        raw = stream.read(8_388_609)
    if len(raw) > 8_388_608:
        raise ContractError("CodeAtlas catalog exceeds 8 MiB")
    catalog = json.loads(raw)
    if catalog["collection"] != settings.collection:
        raise ContractError("CodeAtlas catalog collection mismatch")
    if catalog.get("kind") == "codeatlas_scope_catalog" and catalog["owner"]["ledger"] != str(
        settings.ledger.resolve()
    ):
        raise ContractError("scope catalog ledger ownership mismatch")
    if (
        catalog.get("kind") == "codeatlas_scope_catalog"
        and catalog["owner"].get("backend_uri") != settings.hydradb_uri
    ):
        raise ContractError("scope catalog backend ownership mismatch")
    if catalog.get("state") != "complete":
        raise ContractError("CodeAtlas ingestion did not complete; use a fresh run namespace")
    if any(not name.strip() or len(name) > 256 for name in (start, end)):
        raise ContractError("invalid CodeAtlas path endpoint")
    rid = catalog["repository_id"]
    app = Application(settings)
    query = Query(
        uuid.uuid4().hex,
        settings.collection,
        f"{start} to {end}",
        Strategy.TEMPORAL if as_of else Strategy.GRAPH,
        TemporalQuery(as_of),
        limits(),
        20,
    )
    try:
        result = await app.retrieve(
            query,
            BudgetTracker(query.budget),
            start=identity(settings.collection, rid, start),
            end=identity(settings.collection, rid, end),
            depth=4,
            allow_fallback=False,
        )
        citations = []
        for evidence in result.evidence:
            if catalog.get("kind") == "codeatlas_scope_catalog":
                from .scope_ingestion import resolve_citation

                citations.append(
                    await resolve_citation(
                        app.sources, directory, catalog, evidence.source, evidence.id, evidence.text
                    )
                )
                continue
            chunk = await app.sources.resolve(evidence.source, BudgetTracker(limits()))
            source = catalog["sources"][evidence.source.revision_id]
            if re.fullmatch(r"[0-9a-f]{64}\.txt", source["retained"]) is None:
                raise ContractError("invalid retained source filename")
            retained = directory / source["retained"]
            with retained.open("rb") as stream:
                original = stream.read(8193)
            if len(original) > 8192:
                raise ContractError("CodeAtlas retained citation exceeds 8 KiB")
            prepared = await app.sources.prepared(evidence.source.revision_id)
            if (
                prepared is None
                or prepared.revision.upstream_revision != source["commit"]
                or prepared.revision.source_id
                != source_id(settings.collection, f"codeatlas:{rid}:{source['path']}")
                or normalized_text(original.decode("utf-8")) != prepared.text
                or hashlib.sha256(original).hexdigest() != source["sha256"]
                or evidence.text not in chunk.text
            ):
                raise ContractError("CodeAtlas citation cannot be verified")
            citations.append(
                {
                    "evidence_id": evidence.id,
                    "commit": source["commit"],
                    "path": source["path"],
                    "source_url": retained.resolve().as_uri(),
                    "quote": evidence.text,
                }
            )
        trace = await JsonTraceStore(settings.trace_dir).read(query.query_id)
        if not isinstance(trace, ExecutionTrace):
            raise ContractError("CodeAtlas expected a retrieval trace")
        return {
            "schema_version": 1,
            "kind": "codeatlas_answer",
            "query_id": query.query_id,
            "state": result.state.value,
            "abstained": not bool(citations),
            "interpretation": (
                "static observations or qualified module candidates; "
                "no verified runtime execution or causality"
                if catalog.get("kind") == "codeatlas_scope_catalog"
                else "static or declared relationship path; possible change impact, "
                "not runtime causality"
            ),
            "citations": citations,
            "retrieval": json.loads(dump_result(result)),
            "trace_state": trace.state.value,
        }
    finally:
        await app.close()
