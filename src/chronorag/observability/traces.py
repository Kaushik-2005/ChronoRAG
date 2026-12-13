"""Version-1 execution traces contain identifiers and counters, never query text."""

import json
import math
import re
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from enum import StrEnum
from time import monotonic
from typing import Any

from chronorag.contracts.budgets import ExecutionBudget, Usage
from chronorag.contracts.identity import required_text, validate_collection, validate_id
from chronorag.contracts.models import ExecutionPlan, Query, Strategy
from chronorag.contracts.temporal import parse_timestamp, timestamp, utc
from chronorag.errors import ContractError, ErrorCode


class StepState(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETE = "complete"
    EMPTY = "empty"
    PARTIAL = "partial"
    FAILED = "failed"
    SKIPPED = "skipped"
    CANCELLED = "cancelled"
    TIMED_OUT = "timed_out"


class RunState(StrEnum):
    RUNNING = "running"
    COMPLETE = "complete"
    EMPTY = "empty"
    PARTIAL = "partial"
    FAILED = "failed"
    CANCELLED = "cancelled"
    TIMED_OUT = "timed_out"


def identifier(value: str) -> None:
    if not isinstance(value, str) or re.fullmatch(r"[A-Za-z0-9_-]{1,64}", value) is None:
        raise ContractError("invalid trace step identifier")


def duration(value: float) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ContractError("invalid trace duration")


@dataclass(frozen=True, slots=True)
class StepTrace:
    id: str
    strategy: Strategy
    depends_on: tuple[str, ...]
    fallback_for: str | None
    timeout_seconds: float
    state: StepState = StepState.PENDING
    elapsed_seconds: float = 0.0
    usage: Usage = Usage()
    error_codes: tuple[ErrorCode, ...] = ()
    evidence_ids: tuple[str, ...] = ()
    skip_reason: str | None = None
    resource: str | None = None

    def __post_init__(self) -> None:
        identifier(self.id)
        if not isinstance(self.strategy, Strategy) or self.strategy is Strategy.AUTO:
            raise ContractError("trace step strategy must be concrete")
        if not isinstance(self.state, StepState):
            raise ContractError("invalid trace step state")
        if (
            not isinstance(self.depends_on, tuple)
            or not isinstance(self.error_codes, tuple)
            or (not isinstance(self.evidence_ids, tuple))
        ):
            raise ContractError("trace arrays must be immutable")
        for item in self.depends_on:
            identifier(item)
        if self.fallback_for is not None:
            identifier(self.fallback_for)
        duration(self.timeout_seconds)
        if self.timeout_seconds == 0:
            raise ContractError("trace timeout must be positive")
        duration(self.elapsed_seconds)
        if any(not isinstance(code, ErrorCode) for code in self.error_codes):
            raise ContractError("invalid trace error code")
        for item in self.evidence_ids:
            validate_id(item, "evidence")
        if self.skip_reason not in {
            None,
            "not_needed",
            "dependency_failed",
            "dependency_partial",
            "deadline",
            "cancelled",
        }:
            raise ContractError("invalid trace skip reason")
        if self.resource not in {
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
            "other",
        }:
            raise ContractError("invalid trace resource")


@dataclass(frozen=True, slots=True)
class ExecutionTrace:
    query_id: str
    collection: str
    requested_strategy: Strategy
    planner_version: str
    reason: str
    started_at: datetime
    ended_at: datetime | None
    elapsed_seconds: float
    state: RunState
    limits: ExecutionBudget
    usage: Usage
    steps: tuple[StepTrace, ...]
    error_codes: tuple[ErrorCode, ...] = ()

    def __post_init__(self) -> None:
        required_text(self.query_id, "query_id")
        if len(self.query_id.encode("utf-8")) > 256:
            raise ContractError("trace query id exceeds 256 bytes")
        validate_collection(self.collection)
        if not isinstance(self.requested_strategy, Strategy) or not isinstance(
            self.state, RunState
        ):
            raise ContractError("invalid trace state or strategy")
        if self.planner_version not in {"rules:v1", "manual:v1"}:
            raise ContractError("unsupported trace planner version")
        if self.reason not in {
            "pending",
            "planning_failed",
            "manual",
            "explicit_override",
            "temporal_cutoff",
            "path_endpoints",
            "relational",
            "hybrid",
            "lexical",
            "semantic",
        }:
            raise ContractError("invalid trace reason")
        object.__setattr__(self, "started_at", utc(self.started_at))
        if self.ended_at is not None:
            object.__setattr__(self, "ended_at", utc(self.ended_at))
        duration(self.elapsed_seconds)
        if (
            not isinstance(self.steps, tuple)
            or len(self.steps) > 32
            or len({s.id for s in self.steps}) != len(self.steps)
        ):
            raise ContractError("invalid trace step count or identities")
        if not isinstance(self.error_codes, tuple) or any(
            not isinstance(code, ErrorCode) for code in self.error_codes
        ):
            raise ContractError("invalid trace errors")


class TraceRecorder:
    def __init__(self, query: Query) -> None:
        self._started = monotonic()
        self._step_started: dict[str, float] = {}
        self.trace = ExecutionTrace(
            query.query_id,
            query.collection,
            query.strategy,
            "rules:v1",
            "pending",
            datetime.now(UTC),
            None,
            0.0,
            RunState.RUNNING,
            query.budget,
            Usage(),
            (),
        )

    def plan(self, plan: ExecutionPlan) -> None:
        self.trace = replace(
            self.trace,
            reason=plan.reason,
            planner_version="manual:v1" if plan.reason == "manual" else "rules:v1",
            steps=tuple(
                StepTrace(s.id, s.strategy, s.depends_on, s.fallback_for, s.timeout_seconds)
                for s in plan.steps
            ),
        )

    def step(self, step_id: str) -> StepTrace:
        return next(step for step in self.trace.steps if step.id == step_id)

    def update(self, step_id: str, **changes: Any) -> None:
        self.trace = replace(
            self.trace,
            steps=tuple(
                replace(step, **changes) if step.id == step_id else step
                for step in self.trace.steps
            ),
        )

    def start(self, step_id: str, timeout: float) -> None:
        self._step_started[step_id] = monotonic()
        self.update(step_id, state=StepState.RUNNING, timeout_seconds=timeout)

    def end(self, step_id: str, state: StepState, usage: Usage, **changes: Any) -> None:
        elapsed = max(0.0, monotonic() - self._step_started.get(step_id, monotonic()))
        self.update(step_id, state=state, elapsed_seconds=elapsed, usage=usage, **changes)

    def finish(self, state: RunState, usage: Usage, codes: tuple[ErrorCode, ...] = ()) -> None:
        self.trace = replace(
            self.trace,
            state=state,
            usage=usage,
            error_codes=codes,
            ended_at=datetime.now(UTC),
            elapsed_seconds=max(0.0, monotonic() - self._started),
        )


def dump_trace(trace: ExecutionTrace) -> str:
    payload = {"schema_version": 1, "kind": "execution_trace", **asdict(trace)}
    encoded = json.dumps(
        payload,
        default=lambda value: timestamp(value),
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
    )
    if len(encoded.encode("utf-8")) > 1_048_576:
        raise ContractError("execution trace exceeds 1 MiB")
    return encoded


def load_trace(encoded: str) -> ExecutionTrace:
    def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ContractError("duplicate trace field")
            result[key] = value
        return result

    try:
        if len(encoded.encode("utf-8")) > 1_048_576:
            raise ContractError("execution trace exceeds 1 MiB")
        data = json.loads(encoded, object_pairs_hook=unique_object)
        if (
            not isinstance(data, dict)
            or set(data) != {"schema_version", "kind", *ExecutionTrace.__dataclass_fields__}
            or type(data["schema_version"]) is not int
            or data.pop("schema_version") != 1
            or (data.pop("kind") != "execution_trace")
        ):
            raise ContractError("unsupported execution trace schema")
        if not isinstance(data["steps"], list) or len(data["steps"]) > 32:
            raise ContractError("invalid trace steps")
        steps = []
        if not isinstance(data["error_codes"], list):
            raise ContractError("invalid trace error array")
        for row in data.pop("steps"):
            if not isinstance(row, dict) or set(row) != set(StepTrace.__dataclass_fields__):
                raise ContractError("invalid trace step schema")
            if any(
                not isinstance(row[field], list)
                for field in ("depends_on", "error_codes", "evidence_ids")
            ):
                raise ContractError("invalid trace arrays")
            steps.append(
                StepTrace(
                    **(
                        row
                        | {
                            "strategy": Strategy(row["strategy"]),
                            "state": StepState(row["state"]),
                            "depends_on": tuple(row["depends_on"]),
                            "usage": Usage(**row["usage"]),
                            "error_codes": tuple(ErrorCode(code) for code in row["error_codes"]),
                            "evidence_ids": tuple(row["evidence_ids"]),
                        }
                    ),
                )
            )
        return ExecutionTrace(
            **(
                data
                | {
                    "requested_strategy": Strategy(data["requested_strategy"]),
                    "state": RunState(data["state"]),
                    "started_at": parse_timestamp(data["started_at"]),
                    "ended_at": parse_timestamp(data["ended_at"])
                    if data["ended_at"] is not None
                    else None,
                    "limits": ExecutionBudget(**data["limits"]),
                    "usage": Usage(**data["usage"]),
                    "steps": tuple(steps),
                    "error_codes": tuple(ErrorCode(code) for code in data["error_codes"]),
                }
            )
        )
    except ContractError:
        raise
    except (ValueError, TypeError, KeyError, UnicodeError, RecursionError) as error:
        raise ContractError("invalid execution trace") from error
