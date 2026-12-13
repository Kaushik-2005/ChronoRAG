"""A fixed routing baseline. It makes no model calls or free-text date inference."""

import re

from chronorag.contracts.budgets import BudgetTracker, ExecutionBudget, Usage
from chronorag.contracts.models import ExecutionPlan, PlanStep, Query, Strategy
from chronorag.errors import ChronoRAGError, ContractError, ErrorCode

PLANNER_VERSION = "rules:v1"


class RulesPlanner:
    def __init__(
        self,
        *,
        allow_fallback: bool = True,
        path_requested: bool = False,
        step_timeout: float | None = None,
    ) -> None:
        if step_timeout is not None:
            ExecutionBudget(timeout_seconds=step_timeout)
        self.allow_fallback, self.path_requested, self.step_timeout = (
            allow_fallback,
            path_requested,
            step_timeout,
        )

    async def plan(self, query: Query, budget: BudgetTracker) -> ExecutionPlan:
        if query.budget != budget.limits:
            raise ContractError("query and execution budgets must agree")
        budget.reserve(Usage())
        text = query.text.casefold()
        if not text.strip() or len(text.encode("utf-8")) > 65_536:
            raise ContractError("query is empty or too large")
        dated = query.temporal.as_of is not None or query.temporal.known_at is not None
        if query.strategy is not Strategy.AUTO:
            if dated and query.strategy is not Strategy.TEMPORAL:
                raise ChronoRAGError(
                    ErrorCode.UNSUPPORTED, "time cutoffs require temporal retrieval"
                )
            strategy, reason = query.strategy, "explicit_override"
        elif dated:
            strategy, reason = Strategy.TEMPORAL, "temporal_cutoff"
        elif self.path_requested:
            strategy, reason = Strategy.GRAPH, "path_endpoints"
        elif re.search(
            r"\b(as of|historical|previously|history|used to|before|after|during|since)\b", text
        ):
            raise ContractError(
                "historical auto queries require an explicit as-of or known-at timestamp"
            )
        elif re.search(
            r"\b(depends? on|dependenc(?:y|ies)|related|relationships?|connected|connections?"
            r"|impact|calls|linked|works at|path|reports to)\b",
            text,
        ):
            strategy, reason = Strategy.GRAPH, "relational"
        elif re.search(r"\b(compare|contrast|combine|hybrid|trade-offs?)\b", text):
            strategy, reason = Strategy.HYBRID, "hybrid"
        elif (
            re.search(r"[`\"]|\b(exact|literal|keyword)\b|\w+_\w+|::", text)
            or len(text.split()) <= 3
        ):
            strategy, reason = Strategy.LEXICAL, "lexical"
        else:
            strategy, reason = Strategy.DENSE, "semantic"
        timeout = self.step_timeout or query.budget.timeout_seconds
        primary = PlanStep("primary", strategy, query.text, timeout_seconds=timeout)
        steps: tuple[PlanStep, ...] = (primary,)
        if (
            query.strategy is Strategy.AUTO
            and self.allow_fallback
            and not self.path_requested
            and strategy in {Strategy.DENSE, Strategy.HYBRID, Strategy.GRAPH}
            and query.budget.max_retries > 0
            and min(
                query.budget.max_calls,
                query.budget.max_candidates,
                query.budget.max_tokens,
                query.budget.max_nodes,
            )
            >= 2
        ):
            steps += (
                PlanStep(
                    "fallback",
                    Strategy.LEXICAL,
                    query.text,
                    ("primary",),
                    timeout_seconds=timeout,
                    fallback_for="primary",
                ),
            )
        return ExecutionPlan(query, steps, reason)
