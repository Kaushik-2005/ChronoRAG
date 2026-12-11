import asyncio
import sqlite3
import tempfile
import unittest
from collections.abc import Sequence
from contextlib import closing
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

from chronorag.adapters.sqlite_sources import SQLiteSources
from chronorag.contracts.budgets import BudgetTracker, ExecutionBudget, Usage
from chronorag.contracts.identity import entity_id, source_id
from chronorag.contracts.models import (
    Assertion,
    Chunk,
    Entity,
    ExtractionResult,
    SourceDocument,
    SourceRef,
    SourceRevision,
    WriteState,
)
from chronorag.contracts.temporal import Validity
from chronorag.errors import BudgetExceeded, ChronoRAGError, ContractError, ErrorCode
from chronorag.ingestion.batching import embed_batches
from chronorag.ingestion.pipeline import IngestionPipeline
from chronorag.ingestion.preparation import (
    assertion_id,
    chunk_id,
    normalize,
    read_document,
    validate_extraction,
)
from chronorag.ingestion.records import PreparedRevision

NOW = datetime(2026, 1, 1, tzinfo=UTC)


def budget(**limits: int | float) -> BudgetTracker:
    return BudgetTracker(ExecutionBudget(**limits))


class FixtureChunker:
    version = "fixture:v1"

    def split(self, revision: SourceRevision, text: str, media_type: str) -> tuple[Chunk, ...]:
        return (
            Chunk(
                SourceRef(
                    revision.collection,
                    revision.source_id,
                    revision.revision_id,
                    chunk_id(revision.revision_id, self.version, 0, len(text), text),
                ),
                text,
                0,
                len(text),
                self.version,
            ),
        )


class FixtureExtractor:
    def __init__(self) -> None:
        self.calls = 0
        self.foreign = False

    async def extract(self, chunks: Sequence[Chunk], budget: BudgetTracker) -> ExtractionResult:
        self.calls += 1
        budget.reserve(Usage(calls=1))
        ref = chunks[0].source
        if self.foreign:
            ref = replace(ref, collection="foreign")
        entities = tuple(
            Entity(
                ref.collection,
                entity_id(ref.collection, "Thing", f"fixture:{name}"),
                "Thing",
                f"fixture:{name}",
                name,
            )
            for name in ("Ann", chunks[0].text)
        )
        identifier = assertion_id(
            ref, "fixture:v1", entities[0].id, "RELATED_TO", entities[1].id, Validity()
        )
        assertion = Assertion(
            ref.collection,
            identifier,
            entities[0].id,
            "RELATED_TO",
            entities[1].id,
            (ref,),
            Validity(),
            NOW,
            "fixture:v1",
        )
        return ExtractionResult(entities, (assertion,))


class FixtureGraph:
    """Simulate partial effects; this double does not establish HydraDB compatibility."""

    def __init__(self) -> None:
        self.sources: dict[str, PreparedRevision] = {}
        self.fail = False
        self.block = False
        self.started = asyncio.Event()
        self.calls = 0

    async def upsert(self, prepared: PreparedRevision, budget: BudgetTracker) -> None:
        budget.reserve(Usage(calls=1))
        self.calls += 1
        self.sources[prepared.revision.source_id] = prepared
        self.started.set()
        if self.block:
            await asyncio.Event().wait()
        if self.fail:
            raise ChronoRAGError(ErrorCode.BACKEND_FAILURE, "synthetic graph failure")

    async def remove(
        self, collection: str, source: str, keep: tuple[str, ...], budget: BudgetTracker
    ) -> None:
        budget.reserve(Usage(calls=1))
        if self.fail:
            raise ChronoRAGError(ErrorCode.BACKEND_FAILURE, "synthetic removal failure")
        self.sources.pop(source, None)


class FixtureEmbedder:
    model_id = "fixture-embedding:v1"
    dimensions = 2

    def __init__(self) -> None:
        self.batches: list[int] = []
        self.invalid = False

    async def embed(
        self, texts: Sequence[str], budget: BudgetTracker
    ) -> tuple[tuple[float, ...], ...]:
        budget.reserve(Usage(calls=1, tokens=len(texts)))
        self.batches.append(len(texts))
        return tuple((float("nan") if self.invalid else float(len(t)), 1.0) for t in texts)


class IngestionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.path = Path(self.directory.name) / "sources.sqlite3"
        self.ledger = SQLiteSources(self.path, clock=lambda: NOW)
        self.extractor = FixtureExtractor()
        self.graph = FixtureGraph()
        self.pipeline = self.make_pipeline()
        self.document = SourceDocument("demo", "fixture:notes.md", "r1", b"Acme", "text/plain")

    async def asyncTearDown(self) -> None:
        self.directory.cleanup()

    def make_pipeline(self, embedder: FixtureEmbedder | None = None) -> IngestionPipeline:
        return IngestionPipeline(
            self.ledger,
            FixtureChunker(),
            self.extractor,
            self.graph,
            extraction_version="fixture:v1",
            embedder=embedder,
        )

    def counts(self) -> tuple[int, int, int]:
        with closing(sqlite3.connect(self.path)) as connection:
            return tuple(
                connection.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
                for table in ("revisions", "chunks", "publication_events")
            )

    async def test_duplicate_ingestion_retains_one_revision_and_fact(self) -> None:
        first = await self.pipeline.ingest(self.document, budget())
        second = await self.pipeline.ingest(self.document, budget())
        self.assertEqual(first, second)
        self.assertTrue(second.ready_to_publish)
        self.assertEqual(self.counts(), (1, 1, 1))
        self.assertEqual(self.extractor.calls, 1)
        self.assertEqual(len(self.graph.sources), 1)
        record = (await self.ledger.current("demo"))[0]
        self.assertEqual(await self.ledger.original(record.revision, budget()), b"Acme")
        self.assertEqual(
            await self.ledger.resolve(record.chunks[0].source, budget()), record.chunks[0]
        )
        self.assertIsNone(record.extraction.assertions[0].validity.start)

    async def test_update_preserves_old_citations_and_replaces_publication(self) -> None:
        first = await self.pipeline.ingest(self.document, budget())
        old = (await self.ledger.current("demo"))[0]
        updated = await self.pipeline.ingest(
            replace(self.document, upstream_revision="r2", original=b"Globex"), budget()
        )
        self.assertNotEqual(first.revision.revision_id, updated.revision.revision_id)
        self.assertEqual(self.counts(), (2, 2, 2))
        self.assertEqual((await self.ledger.current("demo"))[0].text, "Globex")
        self.assertEqual(await self.ledger.resolve(old.chunks[0].source, budget()), old.chunks[0])
        self.assertEqual(await self.ledger.original(old.revision, budget()), b"Acme")

    async def test_partial_write_survives_restart_and_reconciliation(self) -> None:
        self.graph.fail = True
        failed = await self.pipeline.ingest(self.document, budget())
        self.assertFalse(failed.ready_to_publish)
        self.assertEqual(await self.ledger.current("demo"), ())
        self.assertEqual(await self.ledger.receipt(failed.revision.revision_id), failed)
        self.ledger = SQLiteSources(self.path)
        self.graph.fail = False
        completed = await self.make_pipeline().reconcile(failed.revision.revision_id, budget())
        self.assertTrue(completed.ready_to_publish)
        self.assertEqual(self.counts(), (1, 1, 1))
        self.assertEqual(self.extractor.calls, 1)

    async def test_failed_update_does_not_publish_over_old_revision(self) -> None:
        original = await self.pipeline.ingest(self.document, budget())
        self.graph.fail = True
        failed = await self.pipeline.ingest(replace(self.document, original=b"Globex"), budget())
        self.assertFalse(failed.ready_to_publish)
        self.assertEqual((await self.ledger.current("demo"))[0].revision, original.revision)
        self.graph.fail = False
        await self.pipeline.reconcile(failed.revision.revision_id, budget())
        self.assertEqual((await self.ledger.current("demo"))[0].text, "Globex")

    async def test_stale_reconciliation_is_rejected_before_graph_write(self) -> None:
        old = await self.pipeline.ingest(self.document, budget())
        await self.pipeline.ingest(replace(self.document, original=b"Globex"), budget())
        calls = self.graph.calls
        with self.assertRaises(ChronoRAGError) as error:
            await self.pipeline.reconcile(old.revision.revision_id, budget())
        self.assertEqual(error.exception.code, ErrorCode.CONFLICT)
        self.assertEqual(self.graph.calls, calls)

    async def test_deletion_is_idempotent_and_retains_resolvable_history(self) -> None:
        receipt = await self.pipeline.ingest(self.document, budget())
        record = (await self.ledger.current("demo"))[0]
        for _ in range(2):
            write = await self.pipeline.delete("demo", receipt.revision.source_id, budget())
            self.assertEqual(write.state, WriteState.COMPLETE)
        self.assertEqual(await self.ledger.current("demo"), ())
        self.assertEqual(self.graph.sources, {})
        self.assertEqual(self.counts(), (1, 1, 2))
        self.assertEqual(
            await self.ledger.resolve(record.chunks[0].source, budget()), record.chunks[0]
        )
        with self.assertRaises(ChronoRAGError):
            await self.pipeline.reconcile(receipt.revision.revision_id, budget())
        await self.pipeline.ingest(self.document, budget())
        self.assertEqual(len(await self.ledger.current("demo")), 1)

    async def test_failed_deletion_is_journaled_and_can_be_retried(self) -> None:
        receipt = await self.pipeline.ingest(self.document, budget())
        self.graph.fail = True
        write = await self.pipeline.delete("demo", receipt.revision.source_id, budget())
        self.assertEqual(write.state, WriteState.UNKNOWN)
        self.assertEqual(await self.ledger.deletion_write(receipt.revision.source_id), write)
        self.assertEqual(await self.ledger.current("demo"), ())
        self.graph.fail = False
        write = await self.pipeline.delete("demo", receipt.revision.source_id, budget())
        self.assertEqual(await self.ledger.deletion_write(receipt.revision.source_id), write)
        self.assertEqual(write.state, WriteState.COMPLETE)

    async def test_foreign_provenance_never_reaches_graph(self) -> None:
        self.extractor.foreign = True
        with self.assertRaises(ContractError):
            await self.pipeline.ingest(self.document, budget())
        self.assertEqual(self.graph.calls, 0)
        self.assertEqual(await self.ledger.current("demo"), ())

    async def test_missing_endpoint_and_duplicate_identity_are_rejected(self) -> None:
        revision = await self.ledger.retain(self.document, budget())
        chunks = FixtureChunker().split(revision, "Acme", "text/plain")
        result = await self.extractor.extract(chunks, budget())
        for invalid in (
            replace(result, entities=result.entities[:1]),
            replace(result, entities=result.entities + result.entities[:1]),
            replace(result, assertions=result.assertions + result.assertions),
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ContractError):
                validate_extraction(invalid, chunks)

    async def test_conflicting_assertions_are_retained_instead_of_overwritten(self) -> None:
        await self.pipeline.ingest(self.document, budget())
        record = (await self.ledger.current("demo"))[0]
        first = record.extraction.assertions[0]
        other = Entity(
            "demo",
            entity_id("demo", "Thing", "fixture:Globex"),
            "Thing",
            "fixture:Globex",
            "Globex",
        )
        second = replace(
            first,
            object_id=other.id,
            id=assertion_id(
                first.sources[0],
                first.extraction_version,
                first.subject_id,
                first.predicate,
                other.id,
                first.validity,
            ),
        )
        result = replace(
            record.extraction,
            entities=record.extraction.entities + (other,),
            assertions=(first, second),
        )
        validate_extraction(result, record.chunks)
        self.assertEqual(len(result.assertions), 2)

    async def test_cancellation_leaves_uncertain_write_and_no_publication(self) -> None:
        self.graph.block = True
        task = asyncio.create_task(self.pipeline.ingest(self.document, budget()))
        await self.graph.started.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        prepared = next(iter(self.graph.sources.values()))
        receipt = await self.ledger.receipt(prepared.revision.revision_id)
        self.assertIsNotNone(receipt)
        self.assertFalse(receipt.ready_to_publish)
        self.assertEqual(receipt.writes[1].state, WriteState.UNKNOWN)
        self.assertEqual(await self.ledger.current("demo"), ())

    async def test_timeout_is_distinct_from_empty_success(self) -> None:
        self.graph.block = True
        with self.assertRaises(ChronoRAGError) as error:
            await self.pipeline.ingest(self.document, budget(timeout_seconds=0.1))
        self.assertEqual(error.exception.code, ErrorCode.TIMEOUT)
        self.assertEqual(await self.ledger.current("demo"), ())

    async def test_pipeline_change_requires_explicit_reindex(self) -> None:
        await self.pipeline.ingest(self.document, budget())
        pipeline = self.make_pipeline(FixtureEmbedder())
        with self.assertRaises(ChronoRAGError) as error:
            await pipeline.ingest(self.document, budget())
        self.assertEqual(error.exception.code, ErrorCode.CONFLICT)

    async def test_candidate_exhaustion_prevents_graph_submission(self) -> None:
        with self.assertRaises(BudgetExceeded):
            await self.pipeline.ingest(self.document, budget(max_candidates=1))
        self.assertEqual(self.graph.calls, 0)
        self.assertEqual(await self.ledger.current("demo"), ())

    async def test_collection_scope_cannot_resolve_or_delete_another_collection(self) -> None:
        receipt = await self.pipeline.ingest(self.document, budget())
        record = (await self.ledger.current("demo"))[0]
        self.assertEqual(await self.ledger.current("other"), ())
        with self.assertRaises(ChronoRAGError):
            await self.ledger.resolve(
                replace(record.chunks[0].source, collection="other"), budget()
            )
        with self.assertRaises(ChronoRAGError):
            await self.pipeline.delete("other", receipt.revision.source_id, budget())

    async def test_embeddings_are_saved_once_with_prepared_revision(self) -> None:
        embedder = FixtureEmbedder()
        pipeline = self.make_pipeline(embedder)
        for _ in range(2):
            result = await pipeline.ingest(self.document, budget())
            self.assertTrue(result.ready_to_publish)
        self.assertEqual(embedder.batches, [1])
        record = (await self.ledger.current("demo"))[0]
        self.assertEqual(record.vectors, ((4.0, 1.0),))
        self.assertEqual(record.embedding_model, embedder.model_id)

    async def test_embedding_batch_size_and_invalid_results(self) -> None:
        embedder = FixtureEmbedder()
        vectors = await embed_batches(embedder, ["x"] * 35, budget(), batch_size=16)
        self.assertEqual(embedder.batches, [16, 16, 3])
        self.assertEqual(len(vectors), 35)
        embedder.invalid = True
        with self.assertRaises(ContractError):
            await embed_batches(embedder, ["x"], budget())
        with self.assertRaises(BudgetExceeded):
            await embed_batches(FixtureEmbedder(), ["x"] * 2, budget(max_tokens=1))

    async def test_normalization_retains_exact_original_bytes(self) -> None:
        document = replace(self.document, original="cafe\u0301\r\n".encode())
        receipt = await self.pipeline.ingest(document, budget())
        self.assertEqual((await self.ledger.current("demo"))[0].text, "café\n")
        self.assertEqual(await self.ledger.original(receipt.revision, budget()), document.original)


class SourceInputTests(unittest.TestCase):
    def test_invalid_content_is_rejected(self) -> None:
        for content in (b"\xff", b" ", b"x\x00y"):
            with self.subTest(content=content), self.assertRaises(ContractError):
                normalize(SourceDocument("demo", "fixture:test", "r1", content, "text/plain"))
        with self.assertRaises(ContractError):
            SourceDocument("demo", "fixture:test", "r1", b"x" * 1_048_577, "text/plain")

    def test_file_reader_enforces_root_and_type(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "corpus"
            corpus.mkdir()
            note = corpus / "notes.md"
            note.write_bytes(b"# Notes\nAnn uses HydraDB.")
            result = read_document(note, root=corpus, collection="demo", revision="r1")
            self.assertEqual(result.locator, note.as_uri())
            self.assertEqual(result.media_type, "text/markdown")
            self.assertEqual(source_id("demo", result.locator), source_id("demo", note.as_uri()))
            with self.assertRaises(ContractError):
                read_document(note, root=corpus / "notes.md", collection="demo", revision="r1")
            outside = root / "outside.txt"
            outside.write_text("private")
            with self.assertRaises(ContractError):
                read_document(outside, root=corpus, collection="demo", revision="r1")
