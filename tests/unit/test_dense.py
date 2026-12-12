import asyncio
from dataclasses import replace
from datetime import UTC, datetime

import pytest

from chronorag.adapters.sqlite_sources import SQLiteSources
from chronorag.contracts.budgets import BudgetTracker, ExecutionBudget, Usage
from chronorag.contracts.identity import stable_id
from chronorag.contracts.models import (
    Capabilities,
    Chunk,
    Diagnostic,
    Evidence,
    ExtractionResult,
    IngestionReceipt,
    Query,
    ResultState,
    RetrievalResult,
    SourceDocument,
    SourceRef,
    StoreWrite,
    Strategy,
    WriteState,
)
from chronorag.contracts.temporal import TemporalQuery, Validity
from chronorag.errors import BudgetExceeded, ChronoRAGError, ErrorCode
from chronorag.ingestion.preparation import chunk_id
from chronorag.ingestion.records import PreparedRevision
from chronorag.retrieval.contracts import VectorHit
from chronorag.retrieval.dense import DenseRetriever, HybridRetriever

NOW = datetime(2026, 1, 1, tzinfo=UTC)


async def publish(ledger, text="A spare wheel fixes a puncture.", revision="r1"):
    record = await ledger.retain(
        SourceDocument("demo", "fixture:note", revision, text.encode(), "text/plain"),
        BudgetTracker(ExecutionBudget()),
    )
    source = SourceRef(
        "demo",
        record.source_id,
        record.revision_id,
        chunk_id(record.revision_id, "fixture:v1", 0, len(text), text),
    )
    prepared = PreparedRevision(
        record,
        text,
        (Chunk(source, text, 0, len(text), "fixture:v1"),),
        ExtractionResult((), ()),
        "fixture:v1",
    )
    receipt = IngestionReceipt(
        record,
        frozenset({"ledger", "graph"}),
        (
            StoreWrite("ledger", WriteState.COMPLETE),
            StoreWrite("graph", WriteState.COMPLETE),
        ),
    )
    await ledger.stage(prepared, receipt)
    await ledger.record(receipt, publish=True)
    return prepared


class Embedder:
    model_id = "fixture:v1"
    dimensions = 2

    def __init__(self):
        self.texts = []
        self.block = False
        self.started = asyncio.Event()

    async def embed(self, texts, budget):
        budget.reserve(Usage(calls=1, tokens=len(texts)))
        self.texts.extend(texts)
        self.started.set()
        if self.block:
            await asyncio.Event().wait()
        return tuple((1.0, 0.5) for _ in texts)


class Index:
    def __init__(self):
        self.hits = None
        self.points = ()

    async def search(self, points, query, *, limit, budget):
        self.points = points
        budget.reserve(Usage(calls=3, candidates=len(points)))
        return (
            tuple(VectorHit(point.source, 1.0) for point in points[:limit])
            if self.hits is None
            else self.hits
        )


def test_dense_evidence_uses_only_published_chunks_and_stable_passage_ids(tmp_path):
    async def run():
        ledger = SQLiteSources(tmp_path / "ledger.sqlite3", clock=lambda: NOW)
        prepared = await publish(ledger)
        embedder, index = Embedder(), Index()
        query = Query("q", "demo", "flat tire", Strategy.DENSE)
        result = await DenseRetriever(ledger, embedder, index, clock=lambda: NOW).retrieve(
            query, BudgetTracker(query.budget)
        )
        assert result.state is ResultState.COMPLETE
        assert embedder.texts == [prepared.text, query.text]
        item = result.evidence[0]
        assert item.strategy is Strategy.DENSE
        assert item.id == stable_id("evidence", item.source.chunk_id, "passage")
        assert (await ledger.resolve(item.source, BudgetTracker(query.budget))).text == item.text
        newer = await publish(ledger, "The recovery email resets a password.", "r2")
        await DenseRetriever(ledger, embedder, index, clock=lambda: NOW).retrieve(
            query, BudgetTracker(query.budget)
        )
        assert {point.source.revision_id for point in index.points} == {newer.revision.revision_id}
        await ledger.tombstone("demo", newer.revision.source_id)
        empty = await DenseRetriever(ledger, embedder, index).retrieve(
            query, BudgetTracker(query.budget)
        )
        assert empty.state is ResultState.PARTIAL  # graph removal is still uncertain
        assert not empty.evidence

    asyncio.run(run())


def test_dense_rejects_foreign_or_stale_index_provenance(tmp_path):
    async def run():
        ledger = SQLiteSources(tmp_path / "ledger.sqlite3", clock=lambda: NOW)
        old = await publish(ledger)
        await publish(ledger, "Updated source text.", "r2")
        index = Index()
        index.hits = (VectorHit(old.chunks[0].source, 1.0),)
        query = Query("q", "demo", "source", Strategy.DENSE)
        result = await DenseRetriever(ledger, Embedder(), index).retrieve(
            query, BudgetTracker(query.budget)
        )
        assert result.state is ResultState.PARTIAL
        assert not result.evidence
        assert result.diagnostics[0].component == "dense_provenance"

    asyncio.run(run())


def test_dense_temporal_budget_timeout_and_cancellation(tmp_path):
    async def run():
        ledger = SQLiteSources(tmp_path / "ledger.sqlite3", clock=lambda: NOW)
        await publish(ledger)
        embedder = Embedder()
        retriever = DenseRetriever(ledger, embedder, Index())
        query = Query("q", "demo", "source", Strategy.DENSE)
        with pytest.raises(ChronoRAGError) as caught:
            await retriever.retrieve(
                replace(query, temporal=TemporalQuery(NOW)), BudgetTracker(query.budget)
            )
        assert caught.value.code is ErrorCode.UNSUPPORTED
        scarce = replace(query, budget=replace(query.budget, max_tokens=1))
        with pytest.raises(BudgetExceeded):
            await retriever.retrieve(scarce, BudgetTracker(scarce.budget))
        embedder.block = True
        quick = replace(query, budget=replace(query.budget, timeout_seconds=0.05))
        with pytest.raises(ChronoRAGError) as caught:
            await retriever.retrieve(quick, BudgetTracker(quick.budget))
        assert caught.value.code is ErrorCode.TIMEOUT
        embedder.started.clear()
        task = asyncio.create_task(retriever.retrieve(query, BudgetTracker(query.budget)))
        await embedder.started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())


class Branch:
    capabilities = Capabilities(frozenset({Strategy.LEXICAL, Strategy.DENSE}))

    def __init__(self, evidence, *, partial=False, fail=False):
        self.evidence, self.partial, self.fail = evidence, partial, fail
        self.called = []

    async def retrieve(self, query, budget):
        self.called.append(query.strategy)
        budget.reserve(Usage(calls=1))
        if self.fail:
            raise ChronoRAGError(ErrorCode.BACKEND_FAILURE, "synthetic branch failure")
        items = tuple(
            replace(item, strategy=query.strategy, rank=rank)
            for rank, item in enumerate(self.evidence, start=1)
        )
        return RetrievalResult(
            query.query_id,
            query.collection,
            ResultState.PARTIAL
            if self.partial
            else (ResultState.COMPLETE if items else ResultState.EMPTY),
            items,
            (Diagnostic(ErrorCode.TIMEOUT, "branch"),) if self.partial else (),
        )


def test_hybrid_uses_ranks_not_raw_scores_and_deduplicates_passages(tmp_path):
    async def run():
        ledger = SQLiteSources(tmp_path / "ledger.sqlite3", clock=lambda: NOW)
        prepared = await publish(ledger)
        ref = prepared.chunks[0].source
        first = Evidence(
            stable_id("evidence", ref.chunk_id, "passage"),
            ref,
            prepared.text,
            Strategy.LEXICAL,
            1,
            Validity(),
            NOW,
            score=1_000_000,
        )
        second_ref = replace(ref, chunk_id=stable_id("chunk", "fixture:second"))
        second = replace(
            first,
            id=stable_id("evidence", second_ref.chunk_id, "passage"),
            source=second_ref,
            score=0.00001,
        )
        lexical, dense = Branch((first, second)), Branch((second, first))
        query = Query("q", "demo", "source", Strategy.HYBRID)
        result = await HybridRetriever(lexical, dense, ledger).retrieve(
            query, BudgetTracker(query.budget)
        )
        assert len(result.evidence) == 2
        assert [item.id for item in result.evidence] == sorted([first.id, second.id])
        assert all(item.score == pytest.approx(1 / 61 + 1 / 62) for item in result.evidence)
        assert all(item.strategy is Strategy.HYBRID for item in result.evidence)
        assert lexical.called == [Strategy.LEXICAL]
        assert dense.called == [Strategy.DENSE]

    asyncio.run(run())


@pytest.mark.parametrize("case", ["empty", "partial", "failure"])
def test_hybrid_empty_partial_and_failure_are_distinct(tmp_path, case):
    async def run():
        ledger = SQLiteSources(tmp_path / "ledger.sqlite3")
        query = Query("q", "demo", "source", Strategy.HYBRID)
        lexical, dense = Branch(()), Branch((), partial=case == "partial", fail=case == "failure")
        retriever = HybridRetriever(lexical, dense, ledger)
        if case == "failure":
            with pytest.raises(ChronoRAGError) as caught:
                await retriever.retrieve(query, BudgetTracker(query.budget))
            assert caught.value.code is ErrorCode.BACKEND_FAILURE
        else:
            result = await retriever.retrieve(query, BudgetTracker(query.budget))
            assert result.state is (ResultState.PARTIAL if case == "partial" else ResultState.EMPTY)

    asyncio.run(run())
