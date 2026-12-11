"""Opt-in live HydraDB acceptance test. No mock establishes backend compatibility."""

import asyncio
import os
import uuid
from dataclasses import replace

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.network, pytest.mark.credentials]


def test_hydradb_ingestion_lifecycle(tmp_path):
    uri = os.getenv("CHRONORAG_TEST_HYDRADB_URI")
    token = os.getenv("CHRONORAG_TEST_HYDRADB_TOKEN")
    if not uri or not token or os.getenv("CHRONORAG_TEST_ISOLATED") != "1":
        pytest.skip("set the isolated HydraDB test URI, token, and explicit isolation flag")
    pytest.importorskip("selfgraph", reason="install the hydradb extra")

    from chronorag.adapters.selfgraph_ingestion import (
        EXTRACTION_VERSION,
        SelfGraphChunker,
        SelfGraphHydraDBProjection,
        SelfGraphRegexExtractor,
    )
    from chronorag.adapters.sqlite_sources import SQLiteSources
    from chronorag.contracts.budgets import BudgetTracker, ExecutionBudget
    from chronorag.contracts.models import SourceDocument, WriteState
    from chronorag.errors import ChronoRAGError, ErrorCode
    from chronorag.ingestion.pipeline import IngestionPipeline

    def budget():
        return BudgetTracker(ExecutionBudget(timeout_seconds=30))

    async def run():
        collection = f"m2-{uuid.uuid4().hex[:16]}"
        ledger = SQLiteSources(tmp_path / "sources.sqlite3")
        projection = SelfGraphHydraDBProjection(uri=uri, token=token, collection=collection)

        class LostAcknowledgement:
            fail_once = True

            async def upsert(self, prepared, budget):
                await projection.upsert(prepared, budget)
                if self.fail_once:
                    self.fail_once = False
                    raise ChronoRAGError(
                        ErrorCode.BACKEND_FAILURE, "synthetic lost acknowledgement"
                    )

            async def remove(self, collection, source, keep, budget):
                await projection.remove(collection, source, keep, budget)

        pipeline = IngestionPipeline(
            ledger,
            SelfGraphChunker(),
            SelfGraphRegexExtractor(),
            LostAcknowledgement(),
            extraction_version=EXTRACTION_VERSION,
        )
        document = SourceDocument(
            collection, "fixture:handbook.md", "r1", b"# Team\nAnn uses Acme.", "text/markdown"
        )
        try:
            await projection.initialize(budget())
            uncertain = await pipeline.ingest(document, budget())
            assert not uncertain.ready_to_publish
            assert not await ledger.current(collection)
            first = await pipeline.reconcile(uncertain.revision.revision_id, budget())
            assert first.ready_to_publish
            before = await projection.graph.relations.list(limit=50)
            second = await pipeline.ingest(document, budget())
            after = await projection.graph.relations.list(limit=50)
            assert first.revision == second.revision
            assert [r.id for r in before.items] == [r.id for r in after.items]
            assert before.items
            for relation in after.items:
                assert relation.source_count == 1
            old_record = (await ledger.current(collection))[0]
            for assertion in old_record.extraction.assertions:
                for source in assertion.sources:
                    assert (await ledger.resolve(source, budget())).text
            updated = await pipeline.ingest(
                replace(document, original=b"# Team\nAnn uses Globex.", upstream_revision="r2"),
                budget(),
            )
            assert updated.ready_to_publish
            hits = await projection.graph.search("Globex", kinds=["passage"], k=10)
            assert hits.hits
            stale = await projection.graph.search("Acme", kinds=["passage"], k=10)
            assert not stale.hits
            assert await ledger.original(first.revision, budget()) == document.original
            write = await pipeline.delete(collection, updated.revision.source_id, budget())
            assert write.state is WriteState.COMPLETE
            assert not (await projection.graph.search("Globex", kinds=["passage"], k=10)).hits
            assert (
                await ledger.resolve(old_record.chunks[0].source, budget()) == old_record.chunks[0]
            )
        finally:
            await projection.close()

    asyncio.run(run())
