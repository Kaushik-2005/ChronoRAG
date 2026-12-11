import asyncio
import unittest
from dataclasses import replace
from datetime import UTC, datetime
from unittest.mock import AsyncMock, patch

import pytest

pytest.importorskip("selfgraph", reason="install the hydradb extra for SDK contract tests")

from chronorag.adapters.selfgraph_ingestion import (  # noqa: E402
    SelfGraphChunker,
    SelfGraphHydraDBProjection,
    SelfGraphRegexExtractor,
)
from chronorag.contracts.budgets import BudgetTracker, ExecutionBudget  # noqa: E402
from chronorag.contracts.identity import revision_id, source_id  # noqa: E402
from chronorag.contracts.models import SourceRevision  # noqa: E402
from chronorag.contracts.temporal import Validity  # noqa: E402
from chronorag.errors import ChronoRAGError, ContractError  # noqa: E402
from chronorag.ingestion.preparation import validate_extraction  # noqa: E402
from chronorag.ingestion.records import PreparedRevision  # noqa: E402


class SDKContractTests(unittest.IsolatedAsyncioTestCase):
    def revision(self) -> SourceRevision:
        source = source_id("demo", "fixture:test")
        return SourceRevision(
            "demo",
            source,
            revision_id(source, "r1", b"fixture"),
            "fixture:original",
            "r1",
            datetime(2026, 1, 1, tzinfo=UTC),
            "nfc-lf:v1",
        )

    async def test_sdk_chunk_spans_and_extraction_resolve_to_core_sources(self) -> None:
        text = "# Team\nAnn works at Acme.\n\n## Database\nBob uses HydraDB."
        revision = self.revision()
        chunker = SelfGraphChunker()
        chunks = chunker.split(revision, text, "text/markdown")
        self.assertEqual(chunks, chunker.split(revision, text, "text/markdown"))
        self.assertEqual(len(chunks), 2)
        for chunk in chunks:
            self.assertEqual(text[chunk.start : chunk.end], chunk.text)
        result = await SelfGraphRegexExtractor().extract(chunks, BudgetTracker(ExecutionBudget()))
        validate_extraction(result, chunks)
        self.assertTrue(result.assertions)
        self.assertEqual({a.predicate for a in result.assertions}, {"RELATED_TO"})
        self.assertTrue(all(a.validity.start is None for a in result.assertions))

    async def test_ambiguous_names_are_rejected_instead_of_merged(self) -> None:
        from selfgraph import Extraction

        chunks = SelfGraphChunker().split(self.revision(), "Acme meets ACME.", "text/plain")
        extractor = SelfGraphRegexExtractor()
        ambiguous = Extraction.model_validate(
            {"entities": [{"type": "Thing", "name": "Acme"}, {"type": "Thing", "name": "ACME"}]}
        )
        with patch.object(extractor._extractor, "extract", AsyncMock(return_value=ambiguous)):
            with self.assertRaises(ContractError):
                await extractor.extract(chunks, BudgetTracker(ExecutionBudget()))

    async def test_projection_uses_validated_ready_facts_without_model_calls(self) -> None:
        revision = self.revision()
        text = "Ann uses HydraDB."
        chunks = SelfGraphChunker().split(revision, text, "text/plain")
        result = await SelfGraphRegexExtractor().extract(chunks, BudgetTracker(ExecutionBudget()))
        prepared = PreparedRevision(revision, text, chunks, result, "fixture:v1")
        projection = SelfGraphHydraDBProjection(
            uri="bolt://127.0.0.1:17687", token="synthetic-placeholder", collection="demo"
        )
        insert_result = AsyncMock()
        insert_result.warnings = []
        mock_text = AsyncMock(return_value=insert_result)
        try:
            with patch.object(projection.graph.insert, "text", mock_text):
                await projection.upsert(prepared, BudgetTracker(ExecutionBudget()))
            arguments = mock_text.call_args.kwargs
            self.assertTrue(arguments["replace_source"])
            self.assertEqual(arguments["source_id"], revision.source_id)
            self.assertIsNone(arguments["facts"].relations[0].event_time)
            self.assertTrue(arguments["facts"].relations[0].evidence)
            self.assertEqual(projection.graph.namespace, "chronorag-demo")
        finally:
            await projection.close()

    async def test_projection_preserves_cancellation(self) -> None:
        projection = SelfGraphHydraDBProjection(
            uri="bolt://127.0.0.1:17687", token="synthetic-placeholder", collection="demo"
        )
        try:
            with patch.object(
                projection.graph, "initialize", AsyncMock(side_effect=asyncio.CancelledError)
            ):
                with self.assertRaises(asyncio.CancelledError):
                    await projection.initialize(BudgetTracker(ExecutionBudget()))
        finally:
            await projection.close()

    async def test_closed_time_interval_is_rejected_before_submission(self) -> None:
        revision = self.revision()
        text = "Ann uses HydraDB."
        chunks = SelfGraphChunker().split(revision, text, "text/plain")
        extraction = await SelfGraphRegexExtractor().extract(
            chunks, BudgetTracker(ExecutionBudget())
        )
        assertion = replace(
            extraction.assertions[0],
            validity=Validity(datetime(2025, 1, 1, tzinfo=UTC), datetime(2026, 1, 1, tzinfo=UTC)),
        )
        prepared = PreparedRevision(
            revision, text, chunks, replace(extraction, assertions=(assertion,)), "fixture:v1"
        )
        projection = SelfGraphHydraDBProjection(
            uri="bolt://127.0.0.1:17687", token="synthetic-placeholder", collection="demo"
        )
        try:
            with self.assertRaises(ChronoRAGError):
                await projection.upsert(prepared, BudgetTracker(ExecutionBudget()))
        finally:
            await projection.close()

    async def test_tokenizer_environment_cannot_silently_change_chunk_ids(self) -> None:
        with patch("chronorag.adapters.selfgraph_ingestion.find_spec", return_value=object()):
            with self.assertRaises(ChronoRAGError):
                SelfGraphChunker().split(self.revision(), "Ann uses HydraDB.", "text/plain")
