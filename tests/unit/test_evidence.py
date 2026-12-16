import asyncio
import threading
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
    Path,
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
from chronorag.errors import BudgetExceeded, ChronoRAGError, ContractError, ErrorCode
from chronorag.evidence.contracts import EvidenceIssue, EvidencePolicy, render_context
from chronorag.evidence.fusion import fuse
from chronorag.evidence.processor import EvidenceProcessor
from chronorag.ingestion.preparation import assertion_id, chunk_id
from chronorag.ingestion.records import PreparedRevision
from chronorag.retrieval.engines import fact_evidence

NOW = datetime(2026, 1, 1, tzinfo=UTC)


class SyntheticCounter:
    # Counts UTF-8 bytes for exact deterministic test bounds, not model tokens.
    def count(self, text):
        return len(text.encode("utf-8"))


def query(**changes):
    return replace(
        Query("q", "demo", "Ann", Strategy.GRAPH, budget=ExecutionBudget(max_tokens=50000)),
        **changes,
    )


async def publish(
    ledger,
    *,
    locator="fixture:note",
    text="Ann uses Acme.",
    validity=None,
    conflict=False,
    recorded_until=None,
):
    revision = await ledger.retain(
        SourceDocument("demo", locator, "v1", text.encode(), "text/plain"),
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
        Entity("demo", entity_id("demo", "Thing", name), "Thing", name, name)
        for name in ("Ann", "Acme", "Globex")
    )
    edges = ((entities[0], entities[1]), (entities[0] if conflict else entities[1], entities[2]))
    validity = validity or Validity(NOW - timedelta(days=10))
    assertions = tuple(
        Assertion(
            "demo",
            assertion_id(source, "fixture:v1", left.id, "RELATED_TO", right.id, validity),
            left.id,
            "RELATED_TO",
            right.id,
            (source,),
            validity,
            NOW,
            "fixture:v1",
            recorded_until=recorded_until,
        )
        for left, right in edges
    )
    prepared = PreparedRevision(
        revision, text, (chunk,), ExtractionResult(entities, assertions), "fixture:v1"
    )
    receipt = IngestionReceipt(
        revision,
        frozenset({"ledger", "graph"}),
        (StoreWrite("ledger", WriteState.COMPLETE), StoreWrite("graph", WriteState.COMPLETE)),
    )
    await ledger.stage(prepared, receipt)
    await ledger.record(receipt, publish=True)
    return prepared


def facts(prepared, *, full_path=False, strategy=Strategy.GRAPH):
    from chronorag.retrieval.contracts import PublishedRevision

    publication = PublishedRevision(prepared, NOW)
    output = []
    for assertion in prepared.extraction.assertions:
        path = (
            Path(
                tuple(e.id for e in prepared.extraction.entities),
                tuple(a.id for a in prepared.extraction.assertions),
            )
            if full_path
            else Path((assertion.subject_id, assertion.object_id), (assertion.id,))
        )
        output.extend(fact_evidence(assertion, publication, strategy, path=path))
    return tuple(replace(item, rank=rank) for rank, item in enumerate(output, 1))


async def process(ledger, items, *, request=None, policy=None, counter=None):
    request = request or query()
    result = RetrievalResult(
        request.query_id,
        request.collection,
        ResultState.COMPLETE if items else ResultState.EMPTY,
        items,
    )
    return await EvidenceProcessor(
        ledger,
        counter or SyntheticCounter(),
        policy=policy or EvidencePolicy(max_context_tokens=10000),
    ).process(request, (result,), BudgetTracker(request.budget), reference_time=NOW)


def test_fusion_rank_scores_ties_and_metadata_conflicts(tmp_path):
    async def run():
        ledger = SQLiteSources(tmp_path / "ledger.sqlite3", clock=lambda: NOW)
        prepared = await publish(ledger)
        items = facts(prepared)
        request = query()
        first = RetrievalResult("q", "demo", ResultState.COMPLETE, items)
        second = RetrievalResult(
            "q",
            "demo",
            ResultState.COMPLETE,
            tuple(replace(item, rank=3 - item.rank) for item in items),
        )
        fused = fuse(request, (first, second))
        assert [hit.evidence.id for hit in fused] == sorted(item.id for item in items)
        assert all(hit.score == pytest.approx(1 / 61 + 1 / 62) for hit in fused)
        bad = replace(second, evidence=(replace(items[0], text="changed"),))
        with pytest.raises(ChronoRAGError) as caught:
            fuse(request, (first, bad))
        assert caught.value.code is ErrorCode.CONFLICT
        with pytest.raises(ContractError):
            fuse(request, (replace(first, query_id="other"),))
        with pytest.raises(ContractError):
            fuse(request, (replace(first, evidence=(replace(items[0], rank=1000),)),))
        with pytest.raises(BudgetExceeded):
            fuse(replace(request, budget=ExecutionBudget(max_candidates=30)), (first,) * 32)

    asyncio.run(run())


def test_verified_facts_and_exact_context_budget(tmp_path):
    async def run():
        ledger = SQLiteSources(tmp_path / "ledger.sqlite3", clock=lambda: NOW)
        items = facts(await publish(ledger))
        value = await process(ledger, items)
        assert value.usable and not value.issues
        assert value.context_tokens == len(render_context(value.evidence).encode())
        exact = value.context_tokens
        assert len((await process(ledger, items, policy=EvidencePolicy(exact))).evidence) == 2
        limited = await process(ledger, items, policy=EvidencePolicy(exact - 1))
        assert len(limited.evidence) == 1 and limited.usable
        assert EvidenceIssue.CONTEXT_LIMIT in limited.issues
        assert limited.context_tokens < exact

    asyncio.run(run())


@pytest.mark.parametrize(
    "field,value",
    [
        ("text", "forged"),
        ("recorded_at", NOW - timedelta(seconds=1)),
        ("validity", Validity()),
        ("id", stable_id("evidence", "forged")),
    ],
)
def test_forged_evidence_is_not_eligible(tmp_path, field, value):
    async def run():
        ledger = SQLiteSources(tmp_path / "ledger.sqlite3", clock=lambda: NOW)
        item = facts(await publish(ledger))[0]
        context = await process(ledger, (replace(item, **{field: value}),))
        assert not context.usable and not context.evidence
        assert EvidenceIssue.PROVENANCE in context.issues

    asyncio.run(run())


def test_whole_paths_are_indivisible_and_require_every_hop(tmp_path):
    async def run():
        ledger = SQLiteSources(tmp_path / "ledger.sqlite3", clock=lambda: NOW)
        items = facts(await publish(ledger), full_path=True)
        complete = await process(ledger, items)
        assert complete.usable and len(complete.evidence) == 2
        limited = await process(ledger, items, policy=EvidencePolicy(complete.context_tokens - 1))
        assert not limited.evidence and not limited.usable
        missing = await process(ledger, items[:1])
        assert not missing.usable and EvidenceIssue.INCOMPLETE_PATH in missing.issues
        one_item = await process(ledger, items, policy=EvidencePolicy(10000, max_items=1))
        assert not one_item.evidence

    asyncio.run(run())


def test_conflicts_require_an_explicit_functional_predicate(tmp_path):
    async def run():
        ledger = SQLiteSources(tmp_path / "ledger.sqlite3", clock=lambda: NOW)
        prepared = await publish(ledger, conflict=True)
        items = facts(prepared)
        assert (await process(ledger, items)).usable
        policy = EvidencePolicy(10000, functional_predicates=frozenset({"RELATED_TO"}))
        context = await process(ledger, items[:1], policy=policy)
        assert not context.usable
        assert EvidenceIssue.CONFLICT in context.issues
        assert set(context.conflict_assertion_ids) == {a.id for a in prepared.extraction.assertions}

    asyncio.run(run())


def test_temporal_boundaries_unknown_dates_and_recorded_visibility(tmp_path):
    async def run():
        ledger = SQLiteSources(tmp_path / "ledger.sqlite3", clock=lambda: NOW)
        ended = facts(await publish(ledger, validity=Validity(NOW - timedelta(days=2), NOW)))
        context = await process(ledger, ended)
        assert not context.usable and EvidenceIssue.TEMPORAL in context.issues
        undated = facts(await publish(ledger, locator="fixture:undated", validity=Validity()))
        current = await process(ledger, undated)
        assert current.usable and current.unknown_validity
        historical = await process(
            ledger,
            tuple(replace(item, strategy=Strategy.TEMPORAL) for item in undated),
            request=query(strategy=Strategy.TEMPORAL, temporal=TemporalQuery(NOW)),
        )
        assert not historical.usable and EvidenceIssue.TEMPORAL in historical.issues
        unpublished = await process(
            ledger,
            undated,
            request=query(temporal=TemporalQuery(known_at=NOW - timedelta(seconds=1))),
        )
        assert not unpublished.usable

    asyncio.run(run())


def test_missing_resolution_and_source_failure_remain_distinct(tmp_path):
    async def run():
        ledger = SQLiteSources(tmp_path / "ledger.sqlite3", clock=lambda: NOW)
        items = facts(await publish(ledger))

        class Sources:
            snapshot = ledger.snapshot
            snapshot_token = ledger.snapshot_token

            def __init__(self, code):
                self.code = code

            async def resolve(self, source, budget):
                raise ChronoRAGError(self.code, "synthetic safe failure")

        context = await process(Sources(ErrorCode.NOT_FOUND), items)
        assert not context.usable and EvidenceIssue.PROVENANCE in context.issues
        with pytest.raises(ChronoRAGError) as caught:
            await process(Sources(ErrorCode.BACKEND_FAILURE), items)
        assert caught.value.code is ErrorCode.BACKEND_FAILURE

    asyncio.run(run())


def test_publication_changes_and_partial_retrieval_block_eligibility(tmp_path):
    async def run():
        ledger = SQLiteSources(tmp_path / "ledger.sqlite3", clock=lambda: NOW)
        items = facts(await publish(ledger))

        class Changing:
            snapshot = ledger.snapshot
            resolve = ledger.resolve

            async def snapshot_token(self, collection):
                return "changed"

        assert EvidenceIssue.PUBLICATION in (await process(Changing(), items)).issues
        from chronorag.contracts.models import Diagnostic

        request = query()
        partial = RetrievalResult(
            "q", "demo", ResultState.PARTIAL, items, (Diagnostic(ErrorCode.TIMEOUT, "retrieval"),)
        )
        context = await EvidenceProcessor(ledger, SyntheticCounter()).process(
            request, (partial,), BudgetTracker(request.budget), reference_time=NOW
        )
        assert not context.usable and EvidenceIssue.PARTIAL_RETRIEVAL in context.issues

    asyncio.run(run())


def test_empty_context_invalid_counters_and_policy(tmp_path):
    async def run():
        ledger = SQLiteSources(tmp_path / "ledger.sqlite3", clock=lambda: NOW)
        assert not (await process(ledger, ())).usable

        class InvalidCounter:
            def count(self, text):
                return -1

        with pytest.raises(ContractError):
            await process(ledger, (), counter=InvalidCounter())
        with pytest.raises(BudgetExceeded):
            await process(ledger, (), policy=EvidencePolicy(1))

    asyncio.run(run())
    with pytest.raises(ContractError):
        EvidencePolicy(max_items=101)
    with pytest.raises(ContractError):
        EvidencePolicy(functional_predicates=frozenset({""}))


def test_source_diversity_is_preserved_before_repeated_source_facts(tmp_path):
    async def run():
        ledger = SQLiteSources(tmp_path / "ledger.sqlite3", clock=lambda: NOW)
        first = await publish(ledger, locator="fixture:first")
        second = await publish(ledger, locator="fixture:second", text="A complementary source.")
        items = (*facts(first), replace(facts(second)[0], rank=3))
        context = await process(ledger, items, policy=EvidencePolicy(10000, max_items=2))
        assert context.usable
        assert {item.source.source_id for item in context.evidence} == {
            first.revision.source_id,
            second.revision.source_id,
        }

    asyncio.run(run())


def test_reranker_cannot_change_verified_content(tmp_path):
    async def run():
        ledger = SQLiteSources(tmp_path / "ledger.sqlite3", clock=lambda: NOW)
        items = facts(await publish(ledger))
        request = query()
        result = RetrievalResult("q", "demo", ResultState.COMPLETE, items)

        class Ranker:
            def __init__(self, change):
                self.change = change

            async def rank(self, query, evidence, budget):
                if self.change:
                    return (replace(evidence[0], text="modified"), *evidence[1:])
                return tuple(reversed(evidence))

        good = await EvidenceProcessor(
            ledger, SyntheticCounter(), policy=EvidencePolicy(10000), reranker=Ranker(False)
        ).process(request, (result,), BudgetTracker(request.budget), reference_time=NOW)
        assert good.evidence[0].id == items[1].id
        with pytest.raises(ContractError):
            await EvidenceProcessor(ledger, SyntheticCounter(), reranker=Ranker(True)).process(
                request, (result,), BudgetTracker(request.budget), reference_time=NOW
            )

    asyncio.run(run())


def test_cancellation_drains_token_count_worker(tmp_path):
    async def run():
        ledger = SQLiteSources(tmp_path / "ledger.sqlite3", clock=lambda: NOW)
        started, release, finished = threading.Event(), threading.Event(), threading.Event()

        class Counter:
            def count(self, text):
                started.set()
                assert release.wait(2)
                finished.set()
                return len(text)

        request = query()
        empty = RetrievalResult("q", "demo", ResultState.EMPTY)
        task = asyncio.create_task(
            EvidenceProcessor(ledger, Counter()).process(
                request, (empty,), BudgetTracker(request.budget), reference_time=NOW
            )
        )
        assert await asyncio.to_thread(started.wait, 2)
        task.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert finished.is_set()

    asyncio.run(run())


def test_processing_deadlines_and_remaining_tokens_are_enforced(tmp_path):
    async def run():
        ledger = SQLiteSources(tmp_path / "ledger.sqlite3", clock=lambda: NOW)
        items = facts(await publish(ledger))

        class Blocked:
            async def snapshot(self, *args, **kwargs):
                await asyncio.Event().wait()

        request = query(budget=ExecutionBudget(timeout_seconds=0.03))
        result = RetrievalResult("q", "demo", ResultState.COMPLETE, items)
        with pytest.raises(ChronoRAGError) as caught:
            await EvidenceProcessor(Blocked(), SyntheticCounter()).process(
                request, (result,), BudgetTracker(request.budget), reference_time=NOW
            )
        assert caught.value.code is ErrorCode.TIMEOUT
        request = query()
        budget = BudgetTracker(request.budget)
        budget.reserve(Usage(tokens=request.budget.max_tokens))
        with pytest.raises(BudgetExceeded):
            await EvidenceProcessor(ledger, SyntheticCounter()).process(
                request, (result,), budget, reference_time=NOW
            )

    asyncio.run(run())


def test_retired_facts_and_forged_path_endpoints_are_excluded(tmp_path):
    async def run():
        ledger = SQLiteSources(tmp_path / "ledger.sqlite3", clock=lambda: NOW)
        prepared = await publish(ledger)
        item = facts(prepared)[0]
        wrong = replace(
            item,
            path=Path(
                (prepared.extraction.entities[0].id, prepared.extraction.entities[2].id),
                item.path.assertion_ids,
            ),
        )
        assert EvidenceIssue.PROVENANCE in (await process(ledger, (wrong,))).issues
        end = NOW + timedelta(days=1)
        retired = await publish(ledger, locator="fixture:retired", recorded_until=end)
        context = await process(
            ledger, facts(retired), request=query(temporal=TemporalQuery(known_at=end))
        )
        assert not context.usable and EvidenceIssue.TEMPORAL in context.issues

    asyncio.run(run())
