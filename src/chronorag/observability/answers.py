"""Sanitized answer traces. No questions, quotations or provider response bodies."""

import json
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from time import monotonic
from typing import Any

from chronorag.contracts.budgets import BudgetTracker, Usage, count
from chronorag.contracts.identity import validate_id
from chronorag.contracts.models import Answer, Query
from chronorag.contracts.temporal import parse_timestamp, timestamp, utc
from chronorag.errors import ContractError, ErrorCode
from chronorag.evidence.contracts import EvidenceIssue
from chronorag.generation.contracts import ABSTENTION_REASONS, MODEL_ID, PROMPT_VERSION, Completion
from chronorag.observability.traces import (
    ExecutionTrace,
    RunState,
    StepState,
    TraceRecorder,
    dump_trace,
    duration,
    load_trace,
)


@dataclass(frozen=True, slots=True)
class AnswerPhase:
    phase: str
    state: StepState
    elapsed_seconds: float
    usage: Usage
    evidence_ids: tuple[str, ...] = ()
    issues: tuple[EvidenceIssue, ...] = ()
    error_codes: tuple[ErrorCode, ...] = ()

    def __post_init__(self) -> None:
        if self.phase not in {
            "configuration",
            "retrieval",
            "evidence",
            "generation",
            "correction",
            "citation_validation",
        }:
            raise ContractError("invalid answer phase")
        if not isinstance(self.state, StepState):
            raise ContractError("invalid answer phase state")
        duration(self.elapsed_seconds)
        for identifier in self.evidence_ids:
            validate_id(identifier, "evidence")
        if any(not isinstance(issue, EvidenceIssue) for issue in self.issues) or any(
            not isinstance(code, ErrorCode) for code in self.error_codes
        ):
            raise ContractError("invalid answer phase diagnostic")


@dataclass(frozen=True, slots=True)
class AnswerTrace:
    execution: ExecutionTrace
    retrievals: tuple[ExecutionTrace, ...] = ()
    phases: tuple[AnswerPhase, ...] = ()
    model: str = MODEL_ID
    prompt_version: str = PROMPT_VERSION
    prompt_tokens: int = 0
    completion_tokens: int = 0
    abstention_reason: str | None = None
    as_of: datetime | None = None
    known_at: datetime | None = None

    @property
    def query_id(self) -> str:
        return self.execution.query_id

    def __post_init__(self) -> None:
        if self.model != MODEL_ID or self.prompt_version != PROMPT_VERSION:
            raise ContractError("unsupported answer model or prompt version")
        if (
            not isinstance(self.retrievals, tuple)
            or not isinstance(self.phases, tuple)
            or (len(self.retrievals) > 3 or len(self.phases) > 20)
        ):
            raise ContractError("answer trace exceeds stage limits")
        if any(
            r.query_id != self.query_id or r.collection != self.execution.collection
            for r in self.retrievals
        ):
            raise ContractError("answer trace retrieval scope mismatch")
        count(self.prompt_tokens, "provider_prompt_tokens")
        count(self.completion_tokens, "provider_completion_tokens")
        for field in ("as_of", "known_at"):
            value = getattr(self, field)
            if value is not None:
                object.__setattr__(self, field, utc(value))
        if self.abstention_reason is not None and self.abstention_reason not in ABSTENTION_REASONS:
            raise ContractError("invalid answer trace abstention reason")


class AnswerRecorder:
    def __init__(self, query: Query) -> None:
        self._root = TraceRecorder(query)
        self._root.trace = replace(self._root.trace, reason="manual", planner_version="manual:v1")
        self.trace = AnswerTrace(
            self._root.trace, as_of=query.temporal.as_of, known_at=query.temporal.known_at
        )
        self._active: tuple[str, float] | None = None

    def start(self, phase: str) -> None:
        self._active = phase, monotonic()

    def end(
        self,
        budget: BudgetTracker,
        state: StepState = StepState.COMPLETE,
        *,
        evidence_ids: tuple[str, ...] = (),
        issues: tuple[EvidenceIssue, ...] = (),
        error_codes: tuple[ErrorCode, ...] = (),
    ) -> None:
        if self._active is None:
            return
        phase, started = self._active
        self.trace = replace(
            self.trace,
            phases=(
                *self.trace.phases,
                AnswerPhase(
                    phase,
                    state,
                    max(0.0, monotonic() - started),
                    budget.usage,
                    evidence_ids,
                    issues,
                    error_codes,
                ),
            ),
        )
        self._active = None

    def retrieval(self, trace: ExecutionTrace) -> None:
        self.trace = replace(self.trace, retrievals=(*self.trace.retrievals, trace))

    def completion(self, response: Completion) -> None:
        self.trace = replace(
            self.trace,
            prompt_tokens=self.trace.prompt_tokens + response.prompt_tokens,
            completion_tokens=self.trace.completion_tokens + response.completion_tokens,
        )

    def cutoffs(self, as_of: datetime, known_at: datetime) -> None:
        self.trace = replace(self.trace, as_of=as_of, known_at=known_at)

    def finish(
        self,
        state: RunState,
        budget: BudgetTracker,
        *,
        answer: Answer | None = None,
        codes: tuple[ErrorCode, ...] = (),
    ) -> None:
        self._root.finish(state, budget.usage, codes)
        self.trace = replace(
            self.trace,
            execution=self._root.trace,
            abstention_reason=answer.reason if answer and answer.abstained else None,
        )


def dump_answer_trace(trace: AnswerTrace) -> str:
    payload = {
        "schema_version": 1,
        "kind": "answer_trace",
        "execution": json.loads(dump_trace(trace.execution)),
        "retrievals": [json.loads(dump_trace(row)) for row in trace.retrievals],
        "phases": [asdict(row) for row in trace.phases],
        "model": trace.model,
        "prompt_version": trace.prompt_version,
        "prompt_tokens": trace.prompt_tokens,
        "completion_tokens": trace.completion_tokens,
        "abstention_reason": trace.abstention_reason,
        "as_of": timestamp(trace.as_of) if trace.as_of is not None else None,
        "known_at": timestamp(trace.known_at) if trace.known_at is not None else None,
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False)
    if len(encoded.encode("utf-8")) > 1_048_576:
        raise ContractError("answer trace exceeds 1 MiB")
    return encoded


def load_answer_trace(encoded: str) -> AnswerTrace:
    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        row: dict[str, Any] = {}
        for key, value in pairs:
            if key in row:
                raise ContractError("duplicate answer trace field")
            row[key] = value
        return row

    try:
        if len(encoded.encode("utf-8")) > 1_048_576:
            raise ContractError("answer trace exceeds 1 MiB")
        data = json.loads(encoded, object_pairs_hook=unique)
        if not isinstance(data, dict) or set(data) != {
            "schema_version",
            "kind",
            *AnswerTrace.__dataclass_fields__,
        }:
            raise ContractError("invalid answer trace schema")
        if (
            type(data["schema_version"]) is not int
            or data.pop("schema_version") != 1
            or data.pop("kind") != "answer_trace"
        ):
            raise ContractError("unsupported answer trace version")
        if (
            not isinstance(data["retrievals"], list)
            or not isinstance(data["phases"], list)
            or len(data["retrievals"]) > 3
            or len(data["phases"]) > 20
        ):
            raise ContractError("invalid answer trace stages")
        phases = []
        for row in data.pop("phases"):
            if (
                not isinstance(row, dict)
                or set(row) != set(AnswerPhase.__dataclass_fields__)
                or any(
                    not isinstance(row[field], list)
                    for field in ("evidence_ids", "issues", "error_codes")
                )
            ):
                raise ContractError("invalid answer phase schema")
            phases.append(
                AnswerPhase(
                    **(
                        row
                        | {
                            "state": StepState(row["state"]),
                            "usage": Usage(**row["usage"]),
                            "evidence_ids": tuple(row["evidence_ids"]),
                            "issues": tuple(EvidenceIssue(v) for v in row["issues"]),
                            "error_codes": tuple(ErrorCode(v) for v in row["error_codes"]),
                        }
                    )
                )
            )
        return AnswerTrace(
            **(
                data
                | {
                    "execution": load_trace(json.dumps(data["execution"])),
                    "retrievals": tuple(load_trace(json.dumps(row)) for row in data["retrievals"]),
                    "phases": tuple(phases),
                    "as_of": parse_timestamp(data["as_of"]) if data["as_of"] is not None else None,
                    "known_at": parse_timestamp(data["known_at"])
                    if data["known_at"] is not None
                    else None,
                }
            )
        )
    except ContractError:
        raise
    except (ValueError, TypeError, KeyError, UnicodeError, RecursionError) as error:
        raise ContractError("invalid answer trace") from error
