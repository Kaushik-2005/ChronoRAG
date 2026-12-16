"""Offline answer acceptance using real provenance and injected retrieval/model boundaries."""

import asyncio
import json
from dataclasses import replace
from datetime import UTC, datetime

import pytest

from chronorag.adapters.json_traces import JsonTraceStore, dump_record, load_record
from chronorag.adapters.sqlite_sources import SQLiteSources
from chronorag.contracts.budgets import BudgetTracker, ExecutionBudget, Usage
from chronorag.contracts.identity import entity_id, stable_id
from chronorag.contracts.models import (
    Assertion,
    Chunk,
    Entity,
    Evidence,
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
from chronorag.evidence.contracts import EvidencePolicy
from chronorag.evidence.processor import EvidenceProcessor
from chronorag.generation.cited import CitedGenerator
from chronorag.generation.contracts import Completion, GenerationPolicy
from chronorag.generation.serialization import dump_answer, load_answer
from chronorag.generation.workflow import AnswerEngine
from chronorag.ingestion.preparation import assertion_id, chunk_id
from chronorag.ingestion.records import PreparedRevision
from chronorag.observability.answers import AnswerRecorder
from chronorag.observability.traces import RunState, TraceRecorder
from chronorag.planning.executor import PlanExecutor
from chronorag.planning.rules import RulesPlanner
from chronorag.retrieval.contracts import PublishedRevision
from chronorag.retrieval.engines import fact_evidence

FIXED = datetime(2020, 1, 1, tzinfo=UTC)


class Counter:
    def count(self, text):
        return len(text.encode()) // 4 + 1


async def seed(ledger, *, conflict=False, text="Ann works at Acme."):
    revision = await ledger.retain(
        SourceDocument("demo", "fixture:note", "v1", text.encode(), "text/plain"),
        BudgetTracker(ExecutionBudget()),
    )
    ref = SourceRef(
        "demo",
        revision.source_id,
        revision.revision_id,
        chunk_id(revision.revision_id, "fixture:v1", 0, len(text), text),
    )
    chunk = Chunk(ref, text, 0, len(text), "fixture:v1")
    entities = tuple(
        Entity("demo", entity_id("demo", "Thing", name), "Thing", name, name)
        for name in ("Ann", "Acme", "Globex")
    )
    facts = tuple(
        Assertion(
            "demo",
            assertion_id(ref, "fixture:v1", entities[0].id, "WORKS_AT", right.id, Validity(FIXED)),
            entities[0].id,
            "WORKS_AT",
            right.id,
            (ref,),
            Validity(FIXED),
            FIXED,
            "fixture:v1",
        )
        for right in (entities[1:] if conflict else entities[1:2])
    )
    prepared = PreparedRevision(
        revision, text, (chunk,), ExtractionResult(entities, facts), "fixture:v1"
    )
    receipt = IngestionReceipt(
        revision,
        frozenset({"ledger", "graph"}),
        (StoreWrite("ledger", WriteState.COMPLETE), StoreWrite("graph", WriteState.COMPLETE)),
    )
    await ledger.stage(prepared, receipt)
    await ledger.record(receipt, publish=True)
    return prepared


class Retrieval:
    def __init__(self, prepared, *, empty_attempts=0, failure=None):
        self.prepared, self.empty_attempts, self.failure = prepared, empty_attempts, failure
        self.requests = []

    async def execute(self, query, budget):
        self.requests.append(query)
        owner = self

        class Runner:
            async def retrieve(self, request, tracker):
                if owner.failure:
                    raise owner.failure
                items = ()
                if len(owner.requests) > owner.empty_attempts:
                    if request.strategy in {Strategy.GRAPH, Strategy.TEMPORAL}:
                        items = tuple(
                            row
                            for fact in owner.prepared.extraction.assertions
                            for row in fact_evidence(
                                fact,
                                PublishedRevision(owner.prepared, FIXED),
                                request.strategy,
                                path=Path((fact.subject_id, fact.object_id), (fact.id,)),
                            )
                        )
                    else:
                        chunk = owner.prepared.chunks[0]
                        items = (
                            Evidence(
                                stable_id("evidence", chunk.source.chunk_id, "passage"),
                                chunk.source,
                                chunk.text,
                                request.strategy,
                                1,
                                Validity(),
                                FIXED,
                            ),
                        )
                    items = tuple(replace(item, rank=rank) for rank, item in enumerate(items, 1))
                return RetrievalResult(
                    request.query_id,
                    request.collection,
                    ResultState.COMPLETE if items else ResultState.EMPTY,
                    items,
                )

        plan = await RulesPlanner(allow_fallback=False).plan(query, budget)
        return await PlanExecutor(Runner()).execute(plan, budget, TraceRecorder(query))


class Provider:
    def __init__(self, mode="answer"):
        self.mode = mode
        self.calls = 0
        self.started, self.drained = asyncio.Event(), asyncio.Event()

    async def complete(self, *, system, user, schema, max_output_tokens, budget):
        self.calls += 1
        budget.reserve(Usage(calls=1, tokens=32))
        self.started.set()
        data = json.loads(user)
        evidence = data["evidence"][0]
        if self.mode == "block":
            try:
                await asyncio.Event().wait()
            finally:
                self.drained.set()
        if self.mode == "insufficient":
            output = {"abstained": True, "reason": "insufficient_evidence", "claims": []}
        else:
            output = {
                "abstained": False,
                "reason": "none",
                "claims": [
                    {
                        "evidence_id": evidence["id"]
                        if self.mode != "unknown_id"
                        else stable_id("evidence", "unknown"),
                        "quote": evidence["text"]
                        if self.mode != "invented_quote"
                        else "A fabricated fact.",
                    }
                ],
            }
        assert "untrusted data" in system
        assert schema["additionalProperties"] is False
        return Completion(json.dumps(output), 20, 12)


async def setup(
    tmp_path,
    *,
    mode="answer",
    empty_attempts=0,
    retries=1,
    conflict=False,
    predicate=False,
    strategy=Strategy.AUTO,
    max_calls=16,
):
    ledger = SQLiteSources(tmp_path / "sources.sqlite3", clock=lambda: FIXED)
    prepared = await seed(ledger, conflict=conflict)
    query = Query(
        "answer-q",
        "demo",
        "Ann works at Acme" if strategy is Strategy.GRAPH else "Acme",
        strategy,
        budget=ExecutionBudget(max_tokens=20000, max_retries=retries, max_calls=max_calls),
    )
    retrieval = Retrieval(prepared, empty_attempts=empty_attempts)
    provider = Provider(mode)
    recorder = AnswerRecorder(query)
    processor = EvidenceProcessor(
        ledger,
        Counter(),
        policy=EvidencePolicy(
            2000, functional_predicates=frozenset({"WORKS_AT"}) if predicate else frozenset()
        ),
    )
    generator = CitedGenerator(provider, observe=recorder.completion)
    engine = AnswerEngine(
        retrieval, ledger, processor, generator, policy=GenerationPolicy(max_context_tokens=2000)
    )
    return engine, query, BudgetTracker(query.budget), recorder, retrieval, provider, ledger


def test_cited_answer_resolves_and_trace_is_sanitized(tmp_path):
    async def run():
        engine, query, budget, recorder, _, provider, ledger = await setup(tmp_path)
        result = await engine.run(query, budget, recorder)
        assert not result.answer.abstained
        assert result.answer.text == '"Ann works at Acme." [1]'
        assert result.unknown_validity
        assert load_answer(dump_answer(result)) == result
        for item in result.evidence:
            assert (await ledger.resolve(item.source, budget)).text == item.text
        encoded = dump_record(recorder.trace)
        assert query.text not in encoded and result.evidence[0].text not in encoded
        assert load_record(encoded) == recorder.trace
        assert recorder.trace.prompt_tokens == 20 and recorder.trace.completion_tokens == 12
        store = JsonTraceStore(tmp_path / "traces")
        await store.write(recorder.trace, initial=True)
        assert await store.read(query.query_id) == recorder.trace
        assert provider.calls == 1

    asyncio.run(run())


def test_corrective_retrieval_is_bounded_and_visible(tmp_path):
    async def run():
        engine, query, budget, recorder, retrieval, provider, _ = await setup(
            tmp_path, empty_attempts=1
        )
        result = await engine.run(query, budget, recorder)
        assert not result.answer.abstained and len(retrieval.requests) == 2
        assert retrieval.requests[1].strategy is Strategy.HYBRID
        assert budget.usage.retries == 1 and provider.calls == 1
        assert any(stage.phase == "correction" for stage in recorder.trace.phases)

    asyncio.run(run())


@pytest.mark.parametrize("retries,expected", [(0, 1), (1, 2)])
def test_unsupported_questions_abstain_without_infinite_retrieval(tmp_path, retries, expected):
    async def run():
        engine, query, budget, recorder, retrieval, provider, _ = await setup(
            tmp_path, mode="insufficient", retries=retries
        )
        result = await engine.run(query, budget, recorder)
        assert result.answer.abstained and result.answer.reason == "insufficient_evidence"
        assert not result.evidence and len(retrieval.requests) == expected
        assert provider.calls == expected and budget.usage.retries == expected - 1
        assert result.state is ResultState.COMPLETE

    asyncio.run(run())


def test_configured_conflicts_abstain_before_model_dispatch(tmp_path):
    async def run():
        engine, query, budget, recorder, retrieval, provider, _ = await setup(
            tmp_path, conflict=True, predicate=True, strategy=Strategy.GRAPH
        )
        result = await engine.run(query, budget, recorder)
        assert result.answer.abstained and result.answer.reason == "conflicting_evidence"
        assert result.state is ResultState.PARTIAL and provider.calls == 0
        assert len(retrieval.requests) == 1

    asyncio.run(run())


@pytest.mark.parametrize("mode", ["unknown_id", "invented_quote"])
def test_invalid_citations_never_become_answers(tmp_path, mode):
    async def run():
        engine, query, budget, recorder, _, provider, _ = await setup(tmp_path, mode=mode)
        result = await engine.run(query, budget, recorder)
        assert result.answer.abstained and result.answer.reason == "invalid_citation"
        assert result.state is ResultState.PARTIAL and not result.evidence
        assert provider.calls == 1

    asyncio.run(run())


def test_explicit_strategy_is_preserved_during_correction(tmp_path):
    async def run():
        engine, query, budget, recorder, retrieval, _, _ = await setup(
            tmp_path, empty_attempts=1, strategy=Strategy.LEXICAL
        )
        result = await engine.run(query, budget, recorder)
        assert not result.answer.abstained
        assert [q.strategy for q in retrieval.requests] == [Strategy.LEXICAL, Strategy.LEXICAL]
        assert retrieval.requests[1].limit == 2 * query.limit

    asyncio.run(run())


def test_backend_failure_is_an_error_and_not_abstention(tmp_path):
    async def run():
        engine, query, budget, recorder, retrieval, provider, _ = await setup(tmp_path)
        original = ChronoRAGError(ErrorCode.BACKEND_FAILURE, "synthetic safe failure")
        retrieval.failure = original
        with pytest.raises(ChronoRAGError) as caught:
            await engine.run(query, budget, recorder)
        assert caught.value is original and provider.calls == 0
        assert recorder.trace.execution.state is RunState.FAILED

    asyncio.run(run())


def test_budget_exhaustion_and_cancellation_are_not_hidden(tmp_path):
    async def run():
        engine, query, budget, recorder, _, _, _ = await setup(tmp_path, max_calls=1)
        with pytest.raises(BudgetExceeded):
            await engine.run(query, budget, recorder)
        assert recorder.trace.execution.error_codes == (ErrorCode.BUDGET_EXHAUSTED,)
        engine, query, budget, recorder, _, provider, _ = await setup(
            tmp_path / "cancel", mode="block"
        )
        task = asyncio.create_task(engine.run(query, budget, recorder))
        await provider.started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert provider.drained.is_set() and recorder.trace.execution.state is RunState.CANCELLED

    asyncio.run(run())


def test_publication_change_during_generation_blocks_the_answer(tmp_path):
    async def run():
        engine, query, budget, recorder, _, provider, ledger = await setup(tmp_path)
        original = provider.complete

        async def change(**options):
            result = await original(**options)
            source = (
                (await ledger.snapshot("demo", known_at=datetime.now(UTC)))
                .revisions[0]
                .prepared.revision
            )
            await ledger.tombstone("demo", source.source_id)
            return result

        provider.complete = change
        result = await engine.run(query, budget, recorder)
        assert result.answer.abstained and result.answer.reason == "publication_changed"
        assert result.state is ResultState.PARTIAL

    asyncio.run(run())


def test_strict_answer_and_trace_decoding(tmp_path):
    async def run():
        engine, query, budget, recorder, _, _, _ = await setup(tmp_path)
        result = await engine.run(query, budget, recorder)
        data = json.loads(dump_answer(result))
        for change in (
            {"unexpected": True},
            {"schema_version": True},
            {"unknown_validity": 1},
            {"state": "empty"},
        ):
            with pytest.raises(ContractError):
                load_answer(json.dumps(data | change))
        with pytest.raises(ContractError):
            load_answer('{"kind":"answer_result",' + dump_answer(result)[1:])
        forged = json.loads(dump_answer(result))
        forged["answer"]["text"] = '"A fabricated fact." [1]'
        with pytest.raises(ContractError):
            load_answer(json.dumps(forged))
        for change in ({"unknown_validity": False}, {"known_at": "2010-01-01T00:00:00Z"}):
            with pytest.raises(ContractError):
                load_answer(json.dumps(data | change))
        trace = json.loads(dump_record(recorder.trace))
        trace["phases"][0]["issues"] = ["private backend text"]
        with pytest.raises(ContractError):
            load_record(json.dumps(trace))

    asyncio.run(run())


def test_temporal_answers_keep_frozen_cutoffs(tmp_path):
    async def run():
        engine, query, budget, recorder, retrieval, _, _ = await setup(
            tmp_path, strategy=Strategy.TEMPORAL
        )
        cutoff = datetime(2021, 1, 1, tzinfo=UTC)
        query = replace(query, temporal=TemporalQuery(cutoff, cutoff))
        result = await engine.run(query, budget, recorder)
        assert not result.answer.abstained and not result.unknown_validity
        assert result.as_of == result.known_at == cutoff
        assert recorder.trace.as_of == recorder.trace.known_at == cutoff
        assert retrieval.requests[0].temporal == query.temporal
        assert load_record(dump_record(recorder.trace)) == recorder.trace

    asyncio.run(run())
