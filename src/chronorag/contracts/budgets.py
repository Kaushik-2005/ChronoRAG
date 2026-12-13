"""Immutable limits and atomic reservations for one query's event-loop owner."""

import math
from collections.abc import Callable
from dataclasses import dataclass
from time import monotonic

from chronorag.errors import BudgetExceeded, ContractError


def count(value: int, field: str, minimum: int = 0) -> None:
    if type(value) is not int or value < minimum:
        raise ContractError(f"{field} must be an integer >= {minimum}")


@dataclass(frozen=True, slots=True)
class ExecutionBudget:
    timeout_seconds: float = 30.0
    max_calls: int = 16
    max_candidates: int = 300
    max_tokens: int = 3000
    max_retries: int = 1
    max_depth: int = 4
    max_nodes: int = 200
    max_concurrency: int = 4

    def __post_init__(self) -> None:
        if (
            isinstance(self.timeout_seconds, bool)
            or not isinstance(self.timeout_seconds, (int, float))
            or not math.isfinite(self.timeout_seconds)
            or self.timeout_seconds <= 0
        ):
            raise ContractError("timeout_seconds must be finite and positive")
        for name in (
            "max_calls",
            "max_candidates",
            "max_tokens",
            "max_depth",
            "max_nodes",
            "max_concurrency",
        ):
            count(getattr(self, name), name, 1)
        count(self.max_retries, "max_retries")


@dataclass(frozen=True, slots=True)
class Usage:
    calls: int = 0
    candidates: int = 0
    tokens: int = 0
    retries: int = 0
    nodes: int = 0

    def __post_init__(self) -> None:
        for name in ("calls", "candidates", "tokens", "retries", "nodes"):
            count(getattr(self, name), name)


class BudgetTracker:
    """Reserve before dispatch; failed work is charged. No refund or hidden retry loop.

    One tracker is shared by all steps in one event loop. This synchronous operation
    contains no await. It is not a thread-safe or cross-process quota service.
    """

    def __init__(
        self,
        limits: ExecutionBudget,
        *,
        clock: Callable[[], float] = monotonic,
        parent: "BudgetTracker | None" = None,
    ) -> None:
        self.limits = limits
        self._clock = clock
        self._deadline = clock() + limits.timeout_seconds
        self._usage = Usage()
        self._parent = parent

    def child(self, limits: ExecutionBudget) -> "BudgetTracker":
        for field in ExecutionBudget.__dataclass_fields__:
            if getattr(limits, field) > getattr(self.limits, field):
                raise ContractError("child limits cannot exceed parent limits")
        return BudgetTracker(limits, clock=self._clock, parent=self)

    @property
    def usage(self) -> Usage:
        return self._usage

    @property
    def remaining_seconds(self) -> float:
        own = min(self.limits.timeout_seconds, max(0.0, self._deadline - self._clock()))
        return min(own, self._parent.remaining_seconds) if self._parent else own

    def reserve(self, amount: Usage) -> None:
        if self.remaining_seconds <= 0:
            raise BudgetExceeded("deadline")
        totals = {
            name: getattr(self._usage, name) + getattr(amount, name)
            for name in ("calls", "candidates", "tokens", "retries", "nodes")
        }
        for name, value in totals.items():
            if value > getattr(self.limits, f"max_{name}"):
                raise BudgetExceeded(name)
        if self._parent is not None:
            self._parent.reserve(amount)
        self._usage = Usage(**totals)
