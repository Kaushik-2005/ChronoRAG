import asyncio
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from chronorag.adapters.sqlite_sources import SQLiteSources
from chronorag.contracts.budgets import BudgetTracker, ExecutionBudget, Usage
from chronorag.contracts.identity import entity_id, stable_id
from chronorag.contracts.models import (
    Assertion,
    Chunk,
    Entity,
    ExtractionResult,
    IngestionReceipt,
    Query,
    ResultState,
    SourceDocument,
    SourceRef,
    StoreWrite,
    Strategy,
    WriteState,
)
from chronorag.contracts.temporal import TemporalQuery, Validity
from chronorag.errors import BudgetExceeded, ChronoRAGError, ContractError, ErrorCode
from chronorag.ingestion.preparation import assertion_id, chunk_id
from chronorag.ingestion.records import PreparedRevision
from chronorag.retrieval.contracts import GraphRead, GraphRelation, PassageHit, PathRead
from chronorag.retrieval.engines import GraphRetriever, LexicalRetriever

NOW = datetime(2026, 1, 1, tzinfo=UTC)
OLD = datetime(2020, 1, 1, tzinfo=UTC)
CHANGE = datetime(2022, 1, 1, tzinfo=UTC)


def budget(query):
    return BudgetTracker(query.budget)


async def publish(ledger, *, text="Ann uses Acme.", upstream="r1", validity=None, conflict=False):
    revision = await ledger.retain(
        SourceDocument("demo", "fixture:note.md", upstream, text.encode(), "text/plain"),
        BudgetTracker(ExecutionBudget()),
    )
    source = SourceRef(
        "demo",
        revision.source_id,
        revision.revision_id,
        chunk_id(revision.revision_id, "fixture:v1", 0, len(text), text),
    )
    chunk = Chunk(source, text, 0, len(text), "fixture:v1")
    entities = tuple(
        Entity(
            "demo", entity_id("demo", "Thing", f"fixture:{name}"), "Thing", f"fixture:{name}", name
        )
        for name in ("Ann", "Acme", "Globex")
    )
    selected = validity or Validity()
    pairs = (
        ((entities[0], entities[1]), (entities[0], entities[2]))
        if conflict
        else (tuple(zip(entities, entities[1:], strict=False)))
    )
    assertions = tuple(
        Assertion(
            "demo",
            assertion_id(source, "fixture:v1", left.id, "RELATED_TO", right.id, selected),
            left.id,
            "RELATED_TO",
            right.id,
            (source,),
            selected,
            revision.recorded_at,
            "fixture:v1",
        )
        for left, right in pairs
    )
    prepared = PreparedRevision(
        revision, text, (chunk,), ExtractionResult(entities, assertions), "fixture:v1"
    )
    receipt = IngestionReceipt(
        revision,
        frozenset({"graph", "ledger"}),
        (
            StoreWrite("graph", WriteState.COMPLETE),
            StoreWrite("ledger", WriteState.COMPLETE),
        ),
    )
    await ledger.stage(prepared, receipt)
    await ledger.record(receipt, publish=True)
    return prepared


class Reader:
    collection = "demo"

    def __init__(self, prepared):
        self.hits = (PassageHit(prepared.revision.source_id, prepared.text, 1.0),)
        self.relations = tuple(
            GraphRelation(f"relation:{index}", a.subject_id, a.predicate, a.object_id)
            for index, a in enumerate(prepared.extraction.assertions)
        )
        self.path = PathRead(tuple(e.id for e in prepared.extraction.entities), self.relations)
        self.truncated = False
        self.fail = None
        self.block = False
        self.started = asyncio.Event()
        self.times = None

    async def call(self, options):
        options["budget"].reserve(Usage(calls=1, candidates=len(self.relations)))
        self.times = options["as_of"], options["known_at"]
        self.started.set()
        if self.block:
            await asyncio.Event().wait()
        if self.fail:
            raise self.fail

    async def search(self, text, **options):
        await self.call(options)
        return self.hits

    async def retrieve(self, text, **options):
        await self.call(options)
        return GraphRead(self.relations, self.truncated)

    async def find_path(self, start, end, **options):
        await self.call(options)
        return self.path


def test_passage_identity_scope_ties_and_duplicate_hits(tmp_path):
    async def run():
        ledger = SQLiteSources(tmp_path / "sources.sqlite3", clock=lambda: NOW)
        prepared = await publish(ledger)
        reader = Reader(prepared)
        reader.hits *= 2
        query = Query("q1", "demo", "Acme", Strategy.LEXICAL)
        result = await LexicalRetriever(ledger, reader, clock=lambda: NOW).retrieve(
            query, budget(query)
        )
        assert result.state is ResultState.COMPLETE
        assert len(result.evidence) == 1
        item = result.evidence[0]
        assert item.source == prepared.chunks[0].source
        assert item.id == stable_id("evidence", item.source.chunk_id, "passage")
        assert (await ledger.resolve(item.source, budget(query))).text == item.text
        with pytest.raises(ContractError):
            await LexicalRetriever(ledger, reader).retrieve(
                replace(query, collection="other"), budget(query)
            )

    asyncio.run(run())


def test_stale_passage_is_partial_and_not_exposed(tmp_path):
    async def run():
        ledger = SQLiteSources(tmp_path / "sources.sqlite3", clock=lambda: NOW)
        prepared = await publish(ledger)
        reader = Reader(prepared)
        reader.hits = (PassageHit(prepared.revision.source_id, "outdated text", 1.0),)
        query = Query("q", "demo", "Acme", Strategy.LEXICAL)
        result = await LexicalRetriever(ledger, reader).retrieve(query, budget(query))
        assert result.state is ResultState.PARTIAL
        assert not result.evidence
        assert result.diagnostics[0].code is ErrorCode.NOT_FOUND

    asyncio.run(run())


@pytest.mark.parametrize("change", ["trim", "interior", "substring", "wrong-source"])
def test_passage_whitespace_compatibility_keeps_exact_canonical_provenance(tmp_path, change):
    async def run():
        ledger = SQLiteSources(tmp_path / "sources.sqlite3", clock=lambda: NOW)
        prepared = await publish(ledger, text="  Ann uses Acme.\n\n")
        reader = Reader(prepared)
        text = prepared.text.strip()
        source = prepared.revision.source_id
        if change == "interior":
            text = text.replace("uses", "USED")
        elif change == "substring":
            text = "uses Acme."
        elif change == "wrong-source":
            source = stable_id("source", "other")
        reader.hits = (PassageHit(source, text, 1),)
        query = Query("whitespace", "demo", "Acme", Strategy.LEXICAL)
        result = await LexicalRetriever(ledger, reader, clock=lambda: NOW).retrieve(
            query, budget(query)
        )
        if change == "trim":
            assert result.state is ResultState.COMPLETE
            assert result.evidence[0].text == prepared.chunks[0].text
            assert result.evidence[0].source == prepared.chunks[0].source
            assert result.evidence[0].id == stable_id(
                "evidence", prepared.chunks[0].source.chunk_id, "passage"
            )
        else:
            assert result.state is ResultState.PARTIAL and not result.evidence

    asyncio.run(run())


def test_conflicting_objects_are_returned_with_separate_assertion_provenance(tmp_path):
    async def run():
        ledger = SQLiteSources(tmp_path / "sources.sqlite3", clock=lambda: NOW)
        prepared = await publish(ledger, validity=Validity(OLD), conflict=True)
        query = Query("q", "demo", "Ann", Strategy.GRAPH)
        result = await GraphRetriever(ledger, Reader(prepared), clock=lambda: NOW).retrieve(
            query, budget(query)
        )
        assert len(result.evidence) == 2
        assert len({item.path.assertion_ids[0] for item in result.evidence}) == 2
        assert {item.path.entity_ids[-1] for item in result.evidence} == {
            prepared.extraction.entities[1].id,
            prepared.extraction.entities[2].id,
        }

    asyncio.run(run())


def test_unknown_dates_are_not_reported_as_complete_empty_when_sdk_filters_them(tmp_path):
    async def run():
        ledger = SQLiteSources(tmp_path / "sources.sqlite3", clock=lambda: NOW)
        prepared = await publish(ledger)
        reader = Reader(prepared)
        reader.relations = ()
        query = Query("q", "demo", "Ann", Strategy.TEMPORAL, TemporalQuery(OLD, NOW))
        result = await GraphRetriever(ledger, reader, clock=lambda: NOW).retrieve(
            query, budget(query)
        )
        assert result.state is ResultState.PARTIAL
        assert result.diagnostics[0].component == "unknown_validity"

    asyncio.run(run())


def test_source_change_during_backend_read_is_reported(tmp_path):
    async def run():
        ledger = SQLiteSources(tmp_path / "sources.sqlite3", clock=lambda: NOW)
        prepared = await publish(ledger)

        class ChangingReader(Reader):
            async def retrieve(self, text, **options):
                await ledger.tombstone("demo", prepared.revision.source_id)
                return await super().retrieve(text, **options)

        query = Query("q", "demo", "Ann", Strategy.GRAPH)
        result = await GraphRetriever(ledger, ChangingReader(prepared), clock=lambda: NOW).retrieve(
            query, budget(query)
        )
        assert result.state is ResultState.PARTIAL
        assert any(item.component == "publication" for item in result.diagnostics)

    asyncio.run(run())


def test_graph_paths_resolve_all_hops(tmp_path):
    async def run():
        ledger = SQLiteSources(tmp_path / "sources.sqlite3", clock=lambda: NOW)
        prepared = await publish(ledger, validity=Validity(OLD))
        reader = Reader(prepared)
        retriever = GraphRetriever(ledger, reader, clock=lambda: NOW)
        query = Query("q", "demo", "Ann", Strategy.GRAPH)
        result = await retriever.retrieve(query, budget(query))
        assert len(result.evidence) == 2
        assert all(len(item.path.assertion_ids) == 1 for item in result.evidence)
        start, end = prepared.extraction.entities[0].id, prepared.extraction.entities[-1].id
        path_result = await retriever.find_path(query, start, end, budget(query))
        assert path_result.state is ResultState.COMPLETE
        for item in path_result.evidence:
            assert item.path.entity_ids == reader.path.entity_ids
            assert len(item.path.assertion_ids) == 2
            assert await ledger.resolve(item.source, budget(query))

    asyncio.run(run())


@pytest.mark.parametrize(
    "instant,expected", [(OLD - timedelta(microseconds=1), False), (OLD, True), (CHANGE, False)]
)
def test_temporal_half_open_validity(tmp_path, instant, expected):
    async def run():
        ledger = SQLiteSources(tmp_path / "sources.sqlite3", clock=lambda: NOW)
        prepared = await publish(ledger, validity=Validity(OLD, CHANGE))
        reader = Reader(prepared)
        query = Query("q", "demo", "Ann", Strategy.TEMPORAL, TemporalQuery(instant, NOW))
        result = await GraphRetriever(ledger, reader, clock=lambda: NOW).retrieve(
            query, budget(query)
        )
        assert bool(result.evidence) is expected
        assert result.state is (ResultState.COMPLETE if expected else ResultState.EMPTY)
        assert reader.times == (instant, NOW)

    asyncio.run(run())


def test_unknown_validity_is_partial_for_temporal_but_available_for_graph(tmp_path):
    async def run():
        ledger = SQLiteSources(tmp_path / "sources.sqlite3", clock=lambda: NOW)
        prepared = await publish(ledger)
        reader = Reader(prepared)
        retriever = GraphRetriever(ledger, reader, clock=lambda: NOW)
        query = Query("q", "demo", "Ann", Strategy.TEMPORAL, TemporalQuery(OLD, NOW))
        result = await retriever.retrieve(query, budget(query))
        assert result.state is ResultState.PARTIAL
        assert not result.evidence
        assert result.diagnostics[0].component == "unknown_validity"
        graph_query = replace(query, strategy=Strategy.GRAPH, temporal=TemporalQuery())
        assert (await retriever.retrieve(graph_query, budget(graph_query))).evidence

    asyncio.run(run())


def test_recorded_cutoff_and_publication_snapshots_preserve_history(tmp_path):
    async def run():
        clock = [NOW]
        ledger = SQLiteSources(tmp_path / "sources.sqlite3", clock=lambda: clock[0])
        old = await publish(ledger, validity=Validity(OLD, CHANGE))
        clock[0] = NOW + timedelta(days=1)
        new = await publish(
            ledger, text="Ann uses Globex.", upstream="r2", validity=Validity(CHANGE)
        )
        before = await ledger.snapshot("demo", known_at=NOW)
        after = await ledger.snapshot("demo", known_at=clock[0])
        history = await ledger.snapshot("demo", known_at=clock[0], history=True)
        assert before.revisions[0].prepared == old
        assert after.revisions[0].prepared == new
        assert {r.prepared.revision.revision_id for r in history.revisions} == {
            old.revision.revision_id,
            new.revision.revision_id,
        }
        reader = Reader(new)
        query = Query("q", "demo", "Ann", Strategy.TEMPORAL, TemporalQuery(OLD, NOW))
        result = await GraphRetriever(ledger, reader, clock=lambda: clock[0]).retrieve(
            query, budget(query)
        )
        assert result.evidence
        assert {e.source.revision_id for e in result.evidence} == {old.revision.revision_id}
        await ledger.tombstone("demo", new.revision.source_id)
        assert not (await ledger.snapshot("demo", known_at=clock[0])).revisions
        assert (await ledger.snapshot("demo", known_at=NOW)).revisions

    asyncio.run(run())


def test_projection_uncertainty_and_changed_snapshot_are_partial(tmp_path):
    async def run():
        ledger = SQLiteSources(tmp_path / "sources.sqlite3", clock=lambda: NOW)
        prepared = await publish(ledger)
        reader = Reader(prepared)
        query = Query("q", "demo", "Ann", Strategy.GRAPH)
        pending = IngestionReceipt(
            prepared.revision,
            frozenset({"graph", "ledger"}),
            (StoreWrite("ledger", WriteState.COMPLETE), StoreWrite("graph", WriteState.PENDING)),
        )
        await ledger.record(pending)
        result = await GraphRetriever(ledger, reader, clock=lambda: NOW).retrieve(
            query, budget(query)
        )
        assert result.evidence
        assert result.state is ResultState.PARTIAL
        assert any(d.component == "publication" for d in result.diagnostics)

    asyncio.run(run())


@pytest.mark.parametrize("case", ["missing", "cycle", "depth", "empty", "truncated"])
def test_path_limits_and_missing_entities(tmp_path, case):
    async def run():
        ledger = SQLiteSources(tmp_path / "sources.sqlite3", clock=lambda: NOW)
        prepared = await publish(ledger)
        reader = Reader(prepared)
        retriever = GraphRetriever(ledger, reader, clock=lambda: NOW)
        query = Query("q", "demo", "Ann", Strategy.GRAPH)
        start, end = reader.path.entity_ids[0], reader.path.entity_ids[-1]
        if case == "missing":
            start = entity_id("demo", "Thing", "fixture:missing")
            with pytest.raises(ChronoRAGError) as caught:
                await retriever.find_path(query, start, end, budget(query))
            assert caught.value.code is ErrorCode.NOT_FOUND
        elif case == "cycle":
            reader.path = replace(reader.path, entity_ids=(start, start, end))
            with pytest.raises(ContractError):
                await retriever.find_path(query, start, end, budget(query))
        elif case == "depth":
            with pytest.raises(ContractError):
                await GraphRetriever(ledger, reader, depth=1).find_path(
                    query, start, end, budget(query)
                )
        else:
            reader.path = PathRead((), (), case == "truncated")
            result = await retriever.find_path(query, start, end, budget(query))
            assert result.state is (
                ResultState.PARTIAL if case == "truncated" else ResultState.EMPTY
            )

    asyncio.run(run())


def test_errors_budget_deadline_and_cancellation_are_distinct(tmp_path):
    async def run():
        ledger = SQLiteSources(tmp_path / "sources.sqlite3", clock=lambda: NOW)
        prepared = await publish(ledger)
        reader = Reader(prepared)
        retriever = GraphRetriever(ledger, reader, clock=lambda: NOW)
        query = Query("q", "demo", "Ann", Strategy.GRAPH)
        reader.fail = ChronoRAGError(ErrorCode.BACKEND_FAILURE, "synthetic backend failure")
        with pytest.raises(ChronoRAGError) as caught:
            await retriever.retrieve(query, budget(query))
        assert caught.value.code is ErrorCode.BACKEND_FAILURE
        reader.fail = None
        exhausted = budget(query)
        exhausted.reserve(Usage(calls=exhausted.limits.max_calls))
        with pytest.raises(BudgetExceeded):
            await retriever.retrieve(query, exhausted)
        reader.block = True
        quick = replace(query, budget=replace(query.budget, timeout_seconds=0.05))
        with pytest.raises(ChronoRAGError) as caught:
            await retriever.retrieve(quick, budget(quick))
        assert caught.value.code is ErrorCode.TIMEOUT
        reader.started.clear()
        task = asyncio.create_task(retriever.retrieve(query, budget(query)))
        await reader.started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())
