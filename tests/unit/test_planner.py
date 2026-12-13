import asyncio
from dataclasses import replace
from datetime import UTC, datetime

import pytest

from chronorag.contracts.budgets import BudgetTracker, ExecutionBudget, Usage
from chronorag.contracts.identity import stable_id
from chronorag.contracts.models import (
    Diagnostic,
    Evidence,
    ExecutionPlan,
    PlanStep,
    Query,
    ResultState,
    RetrievalResult,
    SourceRef,
    Strategy,
)
from chronorag.contracts.temporal import TemporalQuery, Validity
from chronorag.errors import BudgetExceeded, ChronoRAGError, ContractError, ErrorCode
from chronorag.observability.traces import RunState, StepState, TraceRecorder
from chronorag.planning.executor import PlanExecutor
from chronorag.planning.rules import RulesPlanner


def routed(query, **options):
    return asyncio.run(RulesPlanner(**options).plan(query, BudgetTracker(query.budget)))


@pytest.mark.parametrize(
    "text,strategy",
    [
        ('exact "symbol_name"', Strategy.LEXICAL),
        ("What is the purpose of this engine?", Strategy.DENSE),
        ("Which package depends on HydraDB?", Strategy.GRAPH),
        ("Compare the two storage choices", Strategy.HYBRID),
    ],
)
def test_rules_are_deterministic(text, strategy):
    query = Query("route", "demo", text)
    assert routed(query) == routed(query)
    assert routed(query).steps[0].strategy is strategy


def test_dates_paths_and_explicit_overrides():
    query = Query(
        "date", "demo", "old dependencies", temporal=TemporalQuery(datetime(2020, 1, 1, tzinfo=UTC))
    )
    assert routed(query).steps[0].strategy is Strategy.TEMPORAL
    assert len(routed(query).steps) == 1
    assert (
        routed(replace(query, temporal=TemporalQuery()), path_requested=True).reason
        == "path_endpoints"
    )
    for strategy in Strategy:
        if strategy is Strategy.AUTO:
            continue
        explicit = replace(query, strategy=strategy, temporal=TemporalQuery())
        plan = routed(explicit)
        assert plan.reason == "explicit_override"
        assert len(plan.steps) == 1 and plan.steps[0].strategy is strategy
    with pytest.raises(ContractError, match="timestamp"):
        routed(Query("ambiguous", "demo", "What was used before the upgrade?"))
    with pytest.raises(ChronoRAGError) as caught:
        routed(replace(query, strategy=Strategy.DENSE))
    assert caught.value.code is ErrorCode.UNSUPPORTED


def test_fallback_controls_and_small_budgets():
    query = Query("q", "demo", "Explain the purpose of the engine")
    assert len(routed(query).steps) == 2
    assert len(routed(query, allow_fallback=False).steps) == 1
    assert len(routed(replace(query, budget=ExecutionBudget(max_retries=0))).steps) == 1
    assert len(routed(replace(query, budget=ExecutionBudget(max_nodes=1))).steps) == 1
    with pytest.raises(ContractError):
        routed(query, step_timeout=float("nan"))


@pytest.mark.parametrize(
    "steps",
    [
        (PlanStep("a", Strategy.LEXICAL, "x", ("missing",)),),
        (PlanStep("a", Strategy.LEXICAL, "x", ("b",)), PlanStep("b", Strategy.DENSE, "x", ("a",))),
        (PlanStep("a", Strategy.LEXICAL, "x"), PlanStep("a", Strategy.DENSE, "x")),
    ],
)
def test_invalid_dags(steps):
    with pytest.raises(ContractError):
        ExecutionPlan(Query("q", "demo", "x"), steps)


class Runner:
    def __init__(self, action):
        self.action = action
        self.calls = []

    async def retrieve(self, query, budget):
        self.calls.append((query.strategy, budget))
        return await self.action(query, budget)


async def empty(query, budget):
    return RetrievalResult(query.query_id, query.collection, ResultState.EMPTY)


async def execute(plan, runner):
    recorder = TraceRecorder(plan.query)
    budget = BudgetTracker(plan.query.budget)
    report = await PlanExecutor(runner).execute(plan, budget, recorder)
    return report, budget


def test_empty_never_triggers_fallback():
    plan = routed(Query("q", "demo", "Explain the purpose of the engine"))
    runner = Runner(empty)
    report, budget = asyncio.run(execute(plan, runner))
    assert report.result.state is ResultState.EMPTY
    assert len(runner.calls) == 1
    assert report.trace.steps[1].skip_reason == "not_needed"
    assert budget.usage == Usage(calls=1)


def test_backend_failure_fallback_is_partial_and_charged():
    async def action(query, budget):
        if query.strategy is Strategy.DENSE:
            raise ChronoRAGError(ErrorCode.BACKEND_FAILURE, "private failure text")
        return await empty(query, budget)

    plan = routed(Query("q", "demo", "Explain the purpose of the engine"))
    report, budget = asyncio.run(execute(plan, Runner(action)))
    assert report.failure is None
    assert report.result.state is ResultState.PARTIAL
    assert report.result.diagnostics == (Diagnostic(ErrorCode.BACKEND_FAILURE, "primary"),)
    assert [s.state for s in report.trace.steps] == [StepState.FAILED, StepState.EMPTY]
    assert budget.usage == Usage(calls=2, retries=1)
    assert report.trace.steps[0].usage == Usage(calls=1)
    assert report.trace.steps[1].usage == Usage(calls=1, retries=1)


def test_invalid_input_and_budget_errors_do_not_trigger_fallback():
    for code in (ErrorCode.INVALID_INPUT, ErrorCode.BUDGET_EXHAUSTED):
        original = ChronoRAGError(code, "synthetic")

        async def fail(query, budget, original=original):
            raise original

        report, _ = asyncio.run(
            execute(
                routed(Query("q", "demo", "Explain the purpose of the engine")),
                Runner(fail),
            )
        )
        assert report.failure is original
        assert report.result is None
        assert report.trace.steps[1].skip_reason == "not_needed"


def test_concurrency_dependencies_and_partial_failure():
    async def run():
        ready = asyncio.Event()
        active = set()
        order = []

        async def action(query, budget):
            active.add(query.text)
            order.append(query.text)
            if query.text in {"first", "second"}:
                if len(active) == 2:
                    ready.set()
                await ready.wait()
            if query.text == "second":
                raise ChronoRAGError(ErrorCode.BACKEND_FAILURE, "synthetic")
            return await empty(query, budget)

        query = Query("q", "demo", "root", budget=ExecutionBudget(max_concurrency=2))
        plan = ExecutionPlan(
            query,
            (
                PlanStep("a", Strategy.LEXICAL, "first"),
                PlanStep("b", Strategy.DENSE, "second"),
                PlanStep("c", Strategy.GRAPH, "third", ("a",)),
                PlanStep("d", Strategy.LEXICAL, "blocked", ("b",)),
            ),
        )
        report, _ = await asyncio.wait_for(execute(plan, Runner(action)), 2)
        assert report.result.state is ResultState.PARTIAL
        assert order.index("third") > order.index("first")
        assert "blocked" not in order
        assert report.trace.steps[3].skip_reason == "dependency_failed"

    asyncio.run(run())


def test_concurrency_limit_one():
    async def run():
        active = 0
        maximum = 0

        async def action(query, budget):
            nonlocal active, maximum
            active += 1
            maximum = max(maximum, active)
            await asyncio.sleep(0)
            active -= 1
            return await empty(query, budget)

        query = Query("q", "demo", "root", budget=ExecutionBudget(max_concurrency=1))
        plan = ExecutionPlan(
            query, tuple(PlanStep(str(i), Strategy.LEXICAL, "x") for i in range(3))
        )
        report, _ = await execute(plan, Runner(action))
        assert report.result.state is ResultState.EMPTY and maximum == 1

    asyncio.run(run())


def test_partial_dependencies_block_and_resource_quota_is_reserved_in_the_plan():
    async def action(query, budget):
        return RetrievalResult(
            query.query_id,
            query.collection,
            ResultState.PARTIAL,
            diagnostics=(Diagnostic(ErrorCode.PARTIAL_WRITE, "publication"),),
        )

    query = Query("q", "demo", "x", Strategy.LEXICAL)
    plan = ExecutionPlan(
        query, (PlanStep("a", Strategy.LEXICAL, "x"), PlanStep("b", Strategy.DENSE, "y", ("a",)))
    )
    runner = Runner(action)
    report, _ = asyncio.run(execute(plan, runner))
    assert len(runner.calls) == 1 and report.result.state is ResultState.PARTIAL
    assert report.trace.steps[1].skip_reason == "dependency_partial"
    with pytest.raises(ContractError):
        ExecutionPlan(replace(query, budget=ExecutionBudget(max_nodes=1)), plan.steps)


def test_step_timeout_allows_fallback_and_global_deadline_keeps_completed_work():
    async def action(query, budget):
        if query.strategy is Strategy.DENSE:
            await asyncio.Event().wait()
        return await empty(query, budget)

    query = Query("q", "demo", "Explain the purpose of the engine")
    report, _ = asyncio.run(execute(routed(query, step_timeout=0.02), Runner(action)))
    assert report.result is not None, (report.failure, report.trace)
    assert report.result.state is ResultState.PARTIAL
    assert report.trace.steps[0].state is StepState.TIMED_OUT
    query = replace(query, budget=ExecutionBudget(timeout_seconds=0.03))
    plan = ExecutionPlan(
        query, (PlanStep("a", Strategy.LEXICAL, "x"), PlanStep("b", Strategy.DENSE, "x"))
    )
    report, _ = asyncio.run(execute(plan, Runner(action)))
    assert report.result is not None, (report.failure, report.trace)
    assert report.result.state is ResultState.PARTIAL
    assert report.trace.steps[1].state is StepState.TIMED_OUT
    assert ErrorCode.TIMEOUT in report.trace.error_codes


def test_cancellation_drains_running_steps():
    async def run():
        started, drained = asyncio.Event(), asyncio.Event()

        async def action(query, budget):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                drained.set()

        query = Query("q", "demo", "x", Strategy.LEXICAL)
        recorder = TraceRecorder(query)
        plan = await RulesPlanner().plan(query, BudgetTracker(query.budget))
        task = asyncio.create_task(
            PlanExecutor(Runner(action)).execute(plan, BudgetTracker(query.budget), recorder)
        )
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert drained.is_set()
        assert recorder.trace.state is RunState.CANCELLED
        assert recorder.trace.steps[0].state is StepState.CANCELLED

    asyncio.run(run())


@pytest.mark.parametrize("resource", ["calls", "candidates", "tokens", "nodes"])
def test_step_quota_exhaustion(resource):
    async def action(query, budget):
        budget.reserve(Usage(**{resource: getattr(budget.limits, f"max_{resource}") + 1}))

    query = Query("q", "demo", "x", Strategy.LEXICAL)
    report, budget = asyncio.run(execute(routed(query), Runner(action)))
    assert report.failure.code is ErrorCode.BUDGET_EXHAUSTED
    assert report.trace.steps[0].resource == resource
    assert budget.usage == Usage(calls=1)


def test_child_reservation_is_atomic_across_scopes():
    parent = BudgetTracker(ExecutionBudget(max_nodes=2))
    left = parent.child(replace(parent.limits, max_nodes=1))
    right = parent.child(parent.limits)
    left.reserve(Usage(nodes=1))
    with pytest.raises(BudgetExceeded):
        right.reserve(Usage(nodes=2, tokens=5))
    assert right.usage == Usage()
    assert parent.usage == Usage(nodes=1)
    assert left.usage == Usage(nodes=1)


@pytest.mark.parametrize("conflict", [False, True])
def test_result_order_deduplication_limit_and_conflicting_identity(conflict):
    async def run():
        second_finished = asyncio.Event()

        def evidence(name, strategy, rank):
            source = SourceRef(
                "demo",
                stable_id("source", name),
                stable_id("revision", name),
                stable_id("chunk", name),
            )
            text = (
                "conflicting text"
                if conflict and name == "shared" and strategy is Strategy.DENSE
                else name
            )
            return Evidence(
                stable_id("evidence", name),
                source,
                text,
                strategy,
                rank,
                Validity(),
                datetime(2026, 1, 1, tzinfo=UTC),
            )

        async def action(query, budget):
            if query.strategy is Strategy.LEXICAL:
                await second_finished.wait()
                names = ("first", "shared")
            else:
                names = ("shared", "last")
                second_finished.set()
            items = tuple(
                evidence(name, query.strategy, rank) for rank, name in enumerate(names, 1)
            )
            return RetrievalResult(query.query_id, query.collection, ResultState.COMPLETE, items)

        query = Query("q", "demo", "x", limit=2)
        plan = ExecutionPlan(
            query, (PlanStep("a", Strategy.LEXICAL, "x"), PlanStep("b", Strategy.DENSE, "x"))
        )
        report, _ = await execute(plan, Runner(action))
        if conflict:
            assert report.failure.code is ErrorCode.INVALID_INPUT
            assert report.result is None and report.trace.state is RunState.FAILED
        else:
            assert [item.text for item in report.result.evidence] == ["first", "shared"]
            assert [item.rank for item in report.result.evidence] == [1, 2]
            assert len(report.trace.steps[1].evidence_ids) == 2

    asyncio.run(run())
