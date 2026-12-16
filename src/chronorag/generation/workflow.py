"""Bounded retrieval, evidence assessment and cited generation under one query budget."""

import asyncio
from dataclasses import replace
from datetime import UTC, datetime
from typing import Protocol

from chronorag.contracts.budgets import BudgetTracker, Usage
from chronorag.contracts.interfaces import Generator
from chronorag.contracts.models import Diagnostic, Query, ResultState, Strategy
from chronorag.contracts.temporal import TemporalQuery
from chronorag.errors import ChronoRAGError, ContractError, ErrorCode
from chronorag.evidence.contracts import EvidenceContext, EvidenceIssue, EvidenceSources
from chronorag.evidence.processor import EvidenceProcessor
from chronorag.generation.cited import abstain
from chronorag.generation.contracts import AnswerResult, GenerationPolicy
from chronorag.observability.answers import AnswerRecorder
from chronorag.observability.traces import RunState, StepState
from chronorag.planning.executor import ExecutionReport


class PlannedRetrieval(Protocol):
    async def execute(self, query: Query, budget: BudgetTracker) -> ExecutionReport: ...


class AnswerEngine:
    def __init__(
        self,
        retrieval: PlannedRetrieval,
        sources: EvidenceSources,
        processor: EvidenceProcessor,
        generator: Generator,
        *,
        policy: GenerationPolicy | None = None,
    ) -> None:
        self.retrieval, self.sources, self.processor, self.generator = (
            retrieval,
            sources,
            processor,
            generator,
        )
        self.policy = policy or GenerationPolicy()

    async def run(
        self, query: Query, budget: BudgetTracker, recorder: AnswerRecorder
    ) -> AnswerResult:
        if query.budget != budget.limits or query.query_id != recorder.trace.query_id:
            raise ContractError("answer query, trace and budget must agree")
        now = datetime.now(UTC)
        strategy = query.strategy
        issues: list[Diagnostic] = []
        try:
            async with asyncio.timeout(budget.remaining_seconds):
                for attempt in range(self.policy.max_corrections + 1):
                    recorder.start("retrieval")
                    if budget.remaining_seconds <= 0:
                        raise TimeoutError
                    available = budget.limits.max_tokens - budget.usage.tokens
                    retrieval_tokens = min(budget.limits.max_tokens // 3, available)
                    if retrieval_tokens < 1:
                        from chronorag.errors import BudgetExceeded

                        raise BudgetExceeded("tokens")
                    limits = replace(
                        budget.limits,
                        timeout_seconds=budget.remaining_seconds,
                        max_tokens=retrieval_tokens,
                        max_retries=budget.limits.max_retries - budget.usage.retries,
                    )
                    child = budget.child(limits)
                    request = replace(
                        query,
                        strategy=strategy,
                        budget=limits,
                        limit=min(100, query.limit * (attempt + 1), limits.max_candidates),
                    )
                    report = await self.retrieval.execute(request, child)
                    recorder.retrieval(report.trace)
                    if report.failure is not None:
                        raise report.failure
                    if report.result is None:
                        raise ContractError("retrieval supplied neither a result nor failure")
                    result = report.result
                    issues.extend(
                        Diagnostic(d.code, "retrieval", d.retryable) for d in result.diagnostics
                    )
                    recorder.end(
                        budget,
                        StepState(result.state.value),
                        evidence_ids=tuple(e.id for e in result.evidence),
                    )
                    recorder.start("evidence")
                    context = await self.processor.process(
                        query, (result,), budget, reference_time=now
                    )
                    recorder.cutoffs(context.as_of, context.known_at)
                    recorder.end(
                        budget,
                        StepState.COMPLETE if context.usable else StepState.PARTIAL,
                        evidence_ids=tuple(e.id for e in context.evidence),
                        issues=context.issues,
                    )
                    if context.usable:
                        recorder.start("generation")
                        generation_query = replace(
                            query, temporal=TemporalQuery(context.as_of, context.known_at)
                        )
                        answer = await self.generator.generate(
                            generation_query, context.evidence, budget
                        )
                        if answer.query_id != query.query_id:
                            raise ContractError("generator returned another query identity")
                        if not set(answer.evidence_ids) <= {e.id for e in context.evidence}:
                            answer = abstain(query, "invalid_citation")
                        recorder.end(
                            budget,
                            StepState.COMPLETE if not answer.abstained else StepState.PARTIAL,
                            evidence_ids=answer.evidence_ids,
                        )
                    else:
                        reason = (
                            "conflicting_evidence"
                            if EvidenceIssue.CONFLICT in context.issues
                            else (
                                "insufficient_evidence"
                                if set(context.issues)
                                <= {EvidenceIssue.EMPTY, EvidenceIssue.INCOMPLETE_PATH}
                                else "unsafe_evidence"
                            )
                        )
                        answer = abstain(query, reason)
                    recorder.start("citation_validation")
                    if not answer.abstained:
                        for item in context.evidence:
                            if item.id in answer.evidence_ids:
                                try:
                                    chunk = await self.sources.resolve(item.source, budget)
                                except ChronoRAGError as error:
                                    if error.code is not ErrorCode.NOT_FOUND:
                                        raise
                                    answer = abstain(query, "invalid_citation")
                                    break
                                if chunk.source != item.source or chunk.text != item.text:
                                    answer = abstain(query, "invalid_citation")
                                    break
                    if (
                        await self.sources.snapshot_token(query.collection)
                        != context.snapshot_token
                    ):
                        answer = abstain(query, "publication_changed")
                        issues.append(Diagnostic(ErrorCode.PARTIAL_WRITE, "publication", True))
                    recorder.end(budget, evidence_ids=answer.evidence_ids)
                    may_correct = (
                        answer.abstained
                        and answer.reason == "insufficient_evidence"
                        and attempt < self.policy.max_corrections
                        and budget.usage.retries < budget.limits.max_retries
                    )
                    if may_correct:
                        recorder.start("correction")
                        budget.reserve(Usage(retries=1))
                        if (
                            query.strategy is Strategy.AUTO
                            and not query.temporal.as_of
                            and not query.temporal.known_at
                        ):
                            primary = report.trace.steps[0].strategy
                            strategy = (
                                Strategy.HYBRID
                                if primary in {Strategy.LEXICAL, Strategy.DENSE, Strategy.HYBRID}
                                else primary
                            )
                        recorder.end(budget)
                        continue
                    issues.extend(self._diagnostics(context))
                    if answer.reason == "invalid_citation":
                        issues.append(Diagnostic(ErrorCode.INVALID_INPUT, "citation_validation"))
                    if answer.reason == "conflicting_evidence" and not any(
                        d.code is ErrorCode.CONFLICT for d in issues
                    ):
                        issues.append(Diagnostic(ErrorCode.CONFLICT, "evidence_conflict"))
                    if answer.reason == "untrusted_instructions":
                        issues.append(Diagnostic(ErrorCode.UNSUPPORTED, "generation_safety"))
                    selected = {e.id: e for e in context.evidence}
                    diagnostics = tuple(dict.fromkeys(issues))
                    state = ResultState.PARTIAL if diagnostics else ResultState.COMPLETE
                    outcome = AnswerResult(
                        query.collection,
                        answer,
                        state,
                        context.as_of,
                        context.known_at,
                        tuple(selected[key] for key in answer.evidence_ids),
                        diagnostics,
                        context.unknown_validity if not answer.abstained else False,
                    )
                    recorder.finish(
                        RunState(state.value),
                        budget,
                        answer=answer,
                        codes=tuple(dict.fromkeys(d.code for d in diagnostics)),
                    )
                    return outcome
            raise ContractError("answer workflow did not reach a terminal state")
        except asyncio.CancelledError:
            recorder.end(budget, StepState.CANCELLED)
            recorder.finish(RunState.CANCELLED, budget)
            raise
        except Exception as error:
            if isinstance(error, TimeoutError):
                failure = ChronoRAGError(ErrorCode.TIMEOUT, "answer deadline exceeded")
                failure.__cause__ = error
            elif isinstance(error, ChronoRAGError):
                failure = error
            else:
                failure = ChronoRAGError(ErrorCode.BACKEND_FAILURE, "answer execution failed")
                failure.__cause__ = error
            timed_out = failure.code is ErrorCode.TIMEOUT
            recorder.end(
                budget,
                StepState.TIMED_OUT if timed_out else StepState.FAILED,
                error_codes=(failure.code,),
            )
            recorder.finish(
                RunState.TIMED_OUT if timed_out else RunState.FAILED, budget, codes=(failure.code,)
            )
            if failure is error:
                raise
            raise failure from error

    @staticmethod
    def _diagnostics(context: EvidenceContext) -> list[Diagnostic]:
        codes = {
            EvidenceIssue.PARTIAL_RETRIEVAL: ErrorCode.BACKEND_FAILURE,
            EvidenceIssue.PROVENANCE: ErrorCode.NOT_FOUND,
            EvidenceIssue.TEMPORAL: ErrorCode.UNSUPPORTED,
            EvidenceIssue.INCOMPLETE_PATH: ErrorCode.NOT_FOUND,
            EvidenceIssue.CONFLICT: ErrorCode.CONFLICT,
            EvidenceIssue.PUBLICATION: ErrorCode.PARTIAL_WRITE,
            EvidenceIssue.CONTEXT_LIMIT: ErrorCode.BUDGET_EXHAUSTED,
        }
        return [
            Diagnostic(codes[issue], f"evidence_{issue.value}")
            for issue in context.issues
            if issue in codes
        ]
