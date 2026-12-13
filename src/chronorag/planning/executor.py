"""Bounded DAG execution with shared quotas and deterministic result order."""

import asyncio
from dataclasses import dataclass, field, replace
from typing import Protocol

from chronorag.contracts.budgets import BudgetTracker, Usage
from chronorag.contracts.models import (
    Diagnostic,
    Evidence,
    ExecutionPlan,
    PlanStep,
    Query,
    ResultState,
    RetrievalResult,
)
from chronorag.errors import BudgetExceeded, ChronoRAGError, ContractError, ErrorCode
from chronorag.observability.traces import ExecutionTrace, RunState, StepState, TraceRecorder


class StepRunner(Protocol):
    async def retrieve(self, query: Query, budget: BudgetTracker) -> RetrievalResult: ...


@dataclass(frozen=True, slots=True)
class ExecutionReport:
    result: RetrievalResult | None
    trace: ExecutionTrace
    failure: ChronoRAGError | None = field(default=None, repr=False)


class PlanExecutor:
    def __init__(self, runner: StepRunner) -> None:
        self.runner = runner

    async def execute(
        self,
        plan: ExecutionPlan,
        budget: BudgetTracker,
        recorder: TraceRecorder,
    ) -> ExecutionReport:
        if plan.query.budget != budget.limits:
            raise ContractError("plan and tracker limits differ")
        if (
            recorder.trace.query_id != plan.query.query_id
            or recorder.trace.collection != plan.query.collection
            or recorder.trace.limits != plan.query.budget
        ):
            raise ContractError("trace and plan scope or limits differ")
        recorder.plan(plan)
        events = {step.id: asyncio.Event() for step in plan.steps}
        semaphore = asyncio.Semaphore(budget.limits.max_concurrency)
        results: dict[str, RetrievalResult] = {}
        failures: dict[str, ChronoRAGError] = {}
        count = len(plan.steps)

        async def run(step: PlanStep) -> None:
            child: BudgetTracker | None = None
            try:
                for dependency in step.depends_on:
                    await events[dependency].wait()
                if step.fallback_for:
                    failure = failures.get(step.fallback_for)
                    if failure is None or failure.code not in step.fallback_on:
                        recorder.update(step.id, state=StepState.SKIPPED, skip_reason="not_needed")
                        return
                elif any(
                    recorder.step(dep).state not in {StepState.COMPLETE, StepState.EMPTY}
                    for dep in step.depends_on
                ):
                    reason = (
                        "dependency_partial"
                        if any(
                            recorder.step(dep).state is StepState.PARTIAL for dep in step.depends_on
                        )
                        else "dependency_failed"
                    )
                    recorder.update(step.id, state=StepState.SKIPPED, skip_reason=reason)
                    return
                async with semaphore:
                    remaining = budget.remaining_seconds
                    if remaining <= 0:
                        raise BudgetExceeded("deadline")
                    limits = replace(
                        budget.limits,
                        timeout_seconds=min(step.timeout_seconds, remaining),
                        max_calls=max(1, budget.limits.max_calls // count),
                        max_candidates=max(1, budget.limits.max_candidates // count),
                        max_tokens=max(1, budget.limits.max_tokens // count),
                        max_nodes=max(1, budget.limits.max_nodes // count),
                    )
                    child = budget.child(limits)
                    recorder.start(step.id, limits.timeout_seconds)
                    child.reserve(Usage(calls=1, retries=int(step.fallback_for is not None)))
                    query = replace(
                        plan.query,
                        strategy=step.strategy,
                        text=step.query,
                        budget=limits,
                        limit=min(plan.query.limit, limits.max_candidates),
                    )
                    async with asyncio.timeout(limits.timeout_seconds):
                        result = await self.runner.retrieve(query, child)
                    if (
                        result.query_id != query.query_id
                        or result.collection != query.collection
                        or len(result.evidence) > query.limit
                        or any(item.strategy is not query.strategy for item in result.evidence)
                    ):
                        raise ContractError("step returned an invalid result scope or limit")
                    child.reserve(Usage())
                    results[step.id] = result
                    recorder.end(
                        step.id,
                        StepState(result.state.value),
                        child.usage,
                        evidence_ids=tuple(item.id for item in result.evidence),
                        error_codes=tuple(dict.fromkeys(d.code for d in result.diagnostics)),
                    )
            except asyncio.CancelledError:
                recorder.end(step.id, StepState.CANCELLED, child.usage if child else Usage())
                raise
            except Exception as error:
                if isinstance(error, TimeoutError):
                    failure = ChronoRAGError(ErrorCode.TIMEOUT, "retrieval step timed out")
                    failure.__cause__ = error
                elif isinstance(error, ChronoRAGError):
                    failure = error
                else:
                    failure = ChronoRAGError(ErrorCode.BACKEND_FAILURE, "retrieval step failed")
                    failure.__cause__ = error
                failures[step.id] = failure
                resource = getattr(failure, "resource", None)
                if resource not in {
                    None,
                    "calls",
                    "candidates",
                    "tokens",
                    "retries",
                    "nodes",
                    "deadline",
                    "source_snapshot",
                    "snapshot_chunks",
                    "dense_corpus_chunks",
                    "graph_read",
                }:
                    resource = "other"
                recorder.end(
                    step.id,
                    StepState.TIMED_OUT if failure.code is ErrorCode.TIMEOUT else StepState.FAILED,
                    child.usage if child else Usage(),
                    error_codes=(failure.code,),
                    resource=resource,
                )
            finally:
                events[step.id].set()

        deadline = False
        try:
            if budget.remaining_seconds <= 0:
                raise TimeoutError
            async with asyncio.timeout(budget.remaining_seconds):
                async with asyncio.TaskGroup() as group:
                    for step in plan.steps:
                        group.create_task(run(step), name=f"retrieval-{step.id}")
        except TimeoutError:
            deadline = True
            for traced in recorder.trace.steps:
                if traced.state in {StepState.PENDING, StepState.RUNNING, StepState.CANCELLED}:
                    recorder.update(
                        traced.id,
                        state=StepState.TIMED_OUT,
                        error_codes=(ErrorCode.TIMEOUT,),
                        resource="deadline",
                    )
        except asyncio.CancelledError:
            recorder.finish(RunState.CANCELLED, budget.usage)
            raise

        diagnostics: list[Diagnostic] = []
        evidence: dict[str, Evidence] = {}
        for step in plan.steps:
            if step.id in failures:
                diagnostics.append(Diagnostic(failures[step.id].code, step.id))
            result = results.get(step.id)
            if result is not None:
                diagnostics.extend(result.diagnostics)
                for item in result.evidence:
                    previous = evidence.get(item.id)
                    if previous and (previous.source != item.source or previous.text != item.text):
                        conflict = ContractError("steps returned conflicting evidence identities")
                        recorder.finish(RunState.FAILED, budget.usage, (conflict.code,))
                        return ExecutionReport(None, recorder.trace, conflict)
                    evidence.setdefault(item.id, item)
        if deadline:
            diagnostics.append(Diagnostic(ErrorCode.TIMEOUT, "execution"))
        codes = tuple(dict.fromkeys(d.code for d in diagnostics))
        if not results:
            failure = next((failures[s.id] for s in plan.steps if s.id in failures), None)
            failure = failure or ChronoRAGError(ErrorCode.TIMEOUT, "execution deadline expired")
            recorder.finish(
                RunState.TIMED_OUT if deadline else RunState.FAILED,
                budget.usage,
                codes or (failure.code,),
            )
            return ExecutionReport(None, recorder.trace, failure)
        selected = tuple(
            replace(item, rank=rank)
            for rank, item in enumerate(list(evidence.values())[: plan.query.limit], start=1)
        )
        state = (
            ResultState.PARTIAL
            if diagnostics
            else (ResultState.COMPLETE if selected else ResultState.EMPTY)
        )
        result = RetrievalResult(
            plan.query.query_id, plan.query.collection, state, selected, tuple(diagnostics)
        )
        recorder.finish(RunState(state.value), budget.usage, codes)
        return ExecutionReport(result, recorder.trace)
