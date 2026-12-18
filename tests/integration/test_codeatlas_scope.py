"""Opt-in pinned Requests ingestion on an exclusively owned HydraDB namespace."""

import asyncio
import json
import os
import uuid
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.network, pytest.mark.credentials]
ROOT = Path(__file__).resolve().parents[2]


def test_requests_scope_lifecycle_and_exact_citations(tmp_path):
    uri, token = os.getenv("CHRONORAG_TEST_HYDRADB_URI"), os.getenv("CHRONORAG_TEST_HYDRADB_TOKEN")
    if (
        not uri
        or not token
        or os.getenv("CHRONORAG_TEST_ISOLATED") != "1"
        or os.getenv("CHRONORAG_TEST_REQUESTS_SCOPE") != "1"
    ):
        pytest.skip(
            "set isolated HydraDB settings and CHRONORAG_TEST_REQUESTS_SCOPE=1 "
            "with retained pinned originals/model cache"
        )
    pytest.importorskip("selfgraph")
    pytest.importorskip("tokenizers")
    from apps.codeatlas.analysis import VERSION
    from apps.codeatlas.application import question
    from apps.codeatlas.assessment import assess
    from apps.codeatlas.extraction import CodeExtractor, identity
    from apps.codeatlas.scope_ingestion import budget, preflight, publish, resolve_citation
    from chronorag.adapters.selfgraph_ingestion import SelfGraphChunker, SelfGraphHydraDBProjection
    from chronorag.adapters.selfgraph_retrieval import backend_entity_id
    from chronorag.adapters.sqlite_sources import SQLiteSources
    from chronorag.app import Application
    from chronorag.config import Settings
    from chronorag.contracts.budgets import BudgetTracker, ExecutionBudget
    from chronorag.contracts.models import Query, Strategy, WriteState
    from chronorag.contracts.temporal import TemporalQuery, parse_timestamp
    from chronorag.errors import ChronoRAGError, ContractError, ErrorCode
    from chronorag.ingestion.pipeline import IngestionPipeline

    settings = Settings(
        "requests-" + uuid.uuid4().hex[:20],
        tmp_path / "ledger.sqlite3",
        uri,
        token,
        model_cache=Path(os.getenv("CHRONORAG_TEST_MODEL_CACHE", str(ROOT / ".dist/models"))),
        trace_dir=tmp_path / "traces",
    )
    directory = tmp_path / "catalog"

    async def run():
        plan = await preflight(
            ROOT / "experiments/configs/requests-ingestion-v1.json", settings.model_cache
        )
        protocol = json.loads(
            (ROOT / "experiments/configs/requests-extraction-protocol-v1.json").read_bytes()
        )
        scores = assess(
            plan,
            ROOT / "experiments/fixtures/requests-extraction-v1.json",
            expected_sha256=protocol["labels_sha256"],
        )
        assert scores["meets_targets"] and scores["true_positive"] == 113
        assert len(plan.passages) == 79
        ledger = SQLiteSources(settings.ledger)
        backend = SelfGraphHydraDBProjection(
            uri=uri, token=token, collection=settings.collection, canonical_time_filters=True
        )

        class LostAcknowledgement:
            fail_once = True

            async def upsert(self, prepared, tracker):
                await backend.upsert(prepared, tracker)
                if self.fail_once:
                    self.fail_once = False
                    raise ChronoRAGError(
                        ErrorCode.BACKEND_FAILURE, "synthetic lost acknowledgement after real write"
                    )

            async def remove(self, collection, source, keep, tracker):
                await backend.remove(collection, source, keep, tracker)

        wrapper = LostAcknowledgement()
        try:
            await backend.initialize(budget())
            with pytest.raises(ChronoRAGError, match="incomplete"):
                await publish(plan, settings, directory, projection=wrapper)
            assert json.loads((directory / "catalog.json").read_text())["state"] == "partial"
            with pytest.raises(ContractError, match="complete"):
                await question(
                    settings, directory, "src/requests/adapters.py", "src/requests/compat.py"
                )
            await publish(plan, settings, directory, projection=wrapper)
            assert len(await ledger.current(settings.collection)) == 42
            catalog = json.loads((directory / "catalog.json").read_text())
            history = await ledger.snapshot(
                settings.collection, known_at=datetime.now(UTC), history=True
            )
            assert len(history.revisions) == 79 and len(catalog["originals"]) == 16
            # Resolve every canonical chunk back to exact separately retained original bytes.
            for item in history.revisions:
                for chunk in item.prepared.chunks:
                    citation = await resolve_citation(
                        ledger, directory, catalog, chunk.source, "acceptance", chunk.text
                    )
                    assert citation["original_enclosing_quote"]
                    assert citation["quote"] == chunk.text
            projected = (await backend.graph.relations.list(limit=200)).items
            expected_edges = set()
            for prepared in await ledger.current(settings.collection):
                entities = {entity.id: entity for entity in prepared.extraction.entities}
                for fact in prepared.extraction.assertions:
                    expected_edges.add(
                        (
                            backend_entity_id(entities[fact.subject_id]),
                            fact.predicate,
                            backend_entity_id(entities[fact.object_id]),
                        )
                    )
            assert {(r.from_entity, r.type, r.to_entity) for r in projected} == expected_edges
            before = sorted(r.id for r in projected)
            await publish(plan, settings, directory, projection=wrapper)
            after = sorted(r.id for r in (await backend.graph.relations.list(limit=200)).items)
            assert before == after and len(await ledger.current(settings.collection)) == 42

            current = await question(
                settings,
                directory,
                "src/requests/adapters.py",
                "src/requests/adapters.py:HTTPAdapter.build_connection_pool_key_attributes",
            )
            assert current["state"] == "complete" and not current["abstained"]
            assert {c["commit"] for c in current["citations"]} == {plan.originals[-1].commit}
            boundary = next(o.start for o in plan.originals if o.commit != plan.originals[0].commit)
            historical = await question(
                settings,
                directory,
                "src/requests/adapters.py",
                "src/requests/adapters.py:HTTPAdapter.send",
                boundary - timedelta(microseconds=1),
            )
            assert historical["state"] == "complete" and not historical["abstained"]
            assert {c["commit"] for c in historical["citations"]} == {plan.originals[0].commit}
            exact = await question(
                settings,
                directory,
                "src/requests/adapters.py",
                "src/requests/adapters.py:HTTPAdapter.build_connection_pool_key_attributes",
                boundary,
            )
            assert not exact["abstained"]

            with pytest.raises(ContractError, match="collection"):
                await question(replace(settings, collection="unrelated"), directory, "x", "y")
            old_record = next(
                p.prepared
                for p in history.revisions
                if p.prepared.revision.upstream_revision == plan.originals[0].commit
            )
            item = catalog["sources"][old_record.revision.revision_id]
            retained = directory / catalog["originals"][item["original_revision_id"]]["retained"]
            saved = retained.read_bytes()
            retained.write_bytes(b"tampered")
            try:
                with pytest.raises(ContractError, match="citation"):
                    await resolve_citation(
                        ledger,
                        directory,
                        catalog,
                        old_record.chunks[0].source,
                        "acceptance",
                        old_record.chunks[0].text,
                    )
            finally:
                retained.write_bytes(saved)

            app = Application(settings)
            try:
                # Actual publication checkpoint, independent of selected 2024 validity starts.
                checkpoint = parse_timestamp(
                    catalog["publication_checkpoints"][plan.originals[0].commit]
                )
                query = Query(
                    uuid.uuid4().hex,
                    settings.collection,
                    "qualified method ownership",
                    Strategy.TEMPORAL,
                    TemporalQuery(boundary - timedelta(microseconds=1), checkpoint),
                    ExecutionBudget(
                        timeout_seconds=60, max_calls=64, max_candidates=2000, max_tokens=20000
                    ),
                    20,
                )
                result = await app.retrieve(
                    query,
                    BudgetTracker(query.budget),
                    start=identity(
                        settings.collection, plan.repository_id, "src/requests/adapters.py"
                    ),
                    end=identity(
                        settings.collection,
                        plan.repository_id,
                        "src/requests/adapters.py:HTTPAdapter.send",
                    ),
                    depth=4,
                    allow_fallback=False,
                )
                assert result.evidence
                assert {
                    (await ledger.prepared(e.source.revision_id)).revision.upstream_revision
                    for e in result.evidence
                } == {plan.originals[0].commit}
                # Logical deletion in this disposable namespace preserves old source resolution.
                selected = (await ledger.current(settings.collection))[0]
                pipeline = IngestionPipeline(
                    ledger,
                    SelfGraphChunker(),
                    CodeExtractor(plan.repository_id, version=VERSION),
                    backend,
                    extraction_version=VERSION,
                )
                assert (
                    await pipeline.delete(
                        settings.collection, selected.revision.source_id, budget()
                    )
                ).state is WriteState.COMPLETE
                assert len(await ledger.current(settings.collection)) == 41
                assert await ledger.resolve(selected.chunks[0].source, budget())
                # Real model compatibility; no QA answer-quality or generation evaluation.
                dense = Query(
                    uuid.uuid4().hex,
                    settings.collection,
                    "HTTP adapter configuration",
                    Strategy.DENSE,
                    budget=ExecutionBudget(
                        timeout_seconds=120, max_calls=64, max_candidates=2000, max_tokens=20000
                    ),
                )
                dense_result = await app.retrieve(
                    dense, BudgetTracker(dense.budget), allow_fallback=False
                )
                assert dense_result.evidence and dense_result.state.value == "complete"
            finally:
                await app.close()
        finally:
            await backend.close()

    asyncio.run(run())


def test_fragment_source_identity_preserves_shared_ownership(tmp_path):
    """Minimal regression: a declaration moves to another derived input slot."""
    uri, token = os.getenv("CHRONORAG_TEST_HYDRADB_URI"), os.getenv("CHRONORAG_TEST_HYDRADB_TOKEN")
    if not uri or not token or os.getenv("CHRONORAG_TEST_ISOLATED") != "1":
        pytest.skip("set isolated HydraDB URI, token and isolation flag")
    pytest.importorskip("selfgraph")
    from apps.codeatlas.analysis import analyze
    from apps.codeatlas.application import question
    from apps.codeatlas.scope import Original, ScopePlan, derive, source_lines
    from apps.codeatlas.scope_ingestion import publish
    from chronorag.config import Settings

    path = "pkg/adapter.py"
    body = b"class Adapter:\n    def send(self):\n        pass\n"
    originals, passages = [], []
    change = datetime(2024, 1, 1, tzinfo=UTC)
    for index, raw in enumerate((body, b"# padding input\n" * 40 + body)):
        original = Original(
            str(index + 1) * 40,
            path,
            raw,
            datetime(2020, 1, 1, tzinfo=UTC) if index == 0 else change,
            change if index == 0 else None,
            1,
            len(source_lines(raw.decode())),
            False,
            analyze(path, raw.decode(), {path}),
        )
        originals.append(original)
        passages.extend(derive(original, len))
    locations = [
        p.slot
        for p in passages
        if any(o.relation.right == path + ":Adapter" for o in p.observations)
    ]
    assert len(set(locations)) == 2
    plan = ScopePlan(
        "synthetic-fragments",
        "0" * 64,
        tuple(originals),
        tuple(passages),
        "https://github.com/example/synthetic",
    )
    settings = Settings(
        "fragments-" + uuid.uuid4().hex[:16],
        tmp_path / "ledger.sqlite3",
        uri,
        token,
        trace_dir=tmp_path / "traces",
    )
    directory = tmp_path / "catalog"

    async def run():
        await publish(plan, settings, directory)
        result = await question(settings, directory, path, path + ":Adapter.send")
        assert result["state"] == "complete" and not result["abstained"]
        assert {c["commit"] for c in result["citations"]} == {"2" * 40}
        duplicate = await publish(plan, settings, directory)
        assert duplicate["duplicate"]

    asyncio.run(run())
