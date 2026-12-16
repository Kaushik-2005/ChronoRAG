"""Immutable domain values. Store implementations and model providers remain external."""

import math
import re
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from graphlib import CycleError, TopologicalSorter

from chronorag.contracts.budgets import ExecutionBudget, count
from chronorag.contracts.identity import required_text, validate_collection, validate_id
from chronorag.contracts.temporal import TemporalQuery, Validity, utc
from chronorag.errors import ContractError, ErrorCode


class Strategy(StrEnum):
    LEXICAL = "lexical"
    DENSE = "dense"
    HYBRID = "hybrid"
    GRAPH = "graph"
    TEMPORAL = "temporal"
    AUTO = "auto"


class ResultState(StrEnum):
    COMPLETE = "complete"
    EMPTY = "empty"
    PARTIAL = "partial"


class WriteState(StrEnum):
    PENDING = "pending"
    COMPLETE = "complete"
    FAILED = "failed"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class SourceDocument:
    collection: str
    locator: str
    upstream_revision: str
    original: bytes
    media_type: str

    def __post_init__(self) -> None:
        validate_collection(self.collection)
        for name in ("locator", "upstream_revision", "media_type"):
            required_text(getattr(self, name), name)
        if not isinstance(self.original, bytes):
            raise ContractError("original must be immutable bytes")
        if len(self.original) > 1_048_576:
            raise ContractError("source exceeds 1 MiB limit")


@dataclass(frozen=True, slots=True)
class SourceRef:
    collection: str
    source_id: str
    revision_id: str
    chunk_id: str

    def __post_init__(self) -> None:
        validate_collection(self.collection)
        for name, kind in (
            ("source_id", "source"),
            ("revision_id", "revision"),
            ("chunk_id", "chunk"),
        ):
            validate_id(getattr(self, name), kind)


@dataclass(frozen=True, slots=True)
class SourceRevision:
    collection: str
    source_id: str
    revision_id: str
    original_uri: str
    upstream_revision: str
    recorded_at: datetime
    normalization_version: str

    def __post_init__(self) -> None:
        validate_collection(self.collection)
        validate_id(self.source_id, "source")
        validate_id(self.revision_id, "revision")
        for name in ("original_uri", "upstream_revision", "normalization_version"):
            required_text(getattr(self, name), name)
        object.__setattr__(self, "recorded_at", utc(self.recorded_at))


@dataclass(frozen=True, slots=True)
class Chunk:
    source: SourceRef
    text: str
    start: int
    end: int
    chunking_version: str

    def __post_init__(self) -> None:
        required_text(self.text, "chunk text")
        required_text(self.chunking_version, "chunking_version")
        count(self.start, "start")
        count(self.end, "end", 1)
        if self.end - self.start != len(self.text):
            raise ContractError("chunk offsets must match text length in Unicode code points")


@dataclass(frozen=True, slots=True)
class Entity:
    collection: str
    id: str
    type: str
    external_key: str
    name: str

    def __post_init__(self) -> None:
        validate_collection(self.collection)
        validate_id(self.id, "entity")
        for name in ("type", "external_key", "name"):
            required_text(getattr(self, name), name)


@dataclass(frozen=True, slots=True)
class Assertion:
    collection: str
    id: str
    subject_id: str
    predicate: str
    object_id: str
    sources: tuple[SourceRef, ...]
    validity: Validity
    recorded_at: datetime
    extraction_version: str
    recorded_until: datetime | None = None

    def __post_init__(self) -> None:
        validate_collection(self.collection)
        validate_id(self.id, "assertion")
        validate_id(self.subject_id, "entity")
        validate_id(self.object_id, "entity")
        required_text(self.predicate, "predicate")
        required_text(self.extraction_version, "extraction_version")
        if not isinstance(self.sources, tuple) or not self.sources:
            raise ContractError("assertion must retain source evidence as a tuple")
        if any(source.collection != self.collection for source in self.sources):
            raise ContractError("assertion sources must share its collection")
        object.__setattr__(self, "recorded_at", utc(self.recorded_at))
        if self.recorded_until is not None:
            object.__setattr__(self, "recorded_until", utc(self.recorded_until))
            if self.recorded_until <= self.recorded_at:
                raise ContractError("recorded interval must be non-empty")


@dataclass(frozen=True, slots=True)
class Path:
    entity_ids: tuple[str, ...]
    assertion_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.entity_ids, tuple) or not isinstance(self.assertion_ids, tuple):
            raise ContractError("path components must be immutable tuples")
        if len(self.entity_ids) != len(self.assertion_ids) + 1:
            raise ContractError("path needs one more entity than assertions")
        for identifier in self.entity_ids:
            validate_id(identifier, "entity")
        for identifier in self.assertion_ids:
            validate_id(identifier, "assertion")


@dataclass(frozen=True, slots=True)
class Evidence:
    id: str
    source: SourceRef
    text: str
    strategy: Strategy
    rank: int
    validity: Validity
    recorded_at: datetime
    score: float | None = None
    path: Path | None = None
    recorded_until: datetime | None = None

    def __post_init__(self) -> None:
        validate_id(self.id, "evidence")
        required_text(self.text, "evidence text")
        if not isinstance(self.strategy, Strategy) or self.strategy is Strategy.AUTO:
            raise ContractError("evidence must name its actual retrieval strategy")
        count(self.rank, "rank", 1)
        if self.score is not None and (
            isinstance(self.score, bool)
            or not isinstance(self.score, (int, float))
            or not math.isfinite(self.score)
        ):
            raise ContractError("score must be finite or absent")
        object.__setattr__(self, "recorded_at", utc(self.recorded_at))
        if self.recorded_until is not None:
            object.__setattr__(self, "recorded_until", utc(self.recorded_until))
            if self.recorded_until <= self.recorded_at:
                raise ContractError("recorded interval must be non-empty")


@dataclass(frozen=True, slots=True)
class Query:
    query_id: str
    collection: str
    text: str
    strategy: Strategy = Strategy.AUTO
    temporal: TemporalQuery = field(default_factory=TemporalQuery)
    budget: ExecutionBudget = field(default_factory=ExecutionBudget)
    limit: int = 20

    def __post_init__(self) -> None:
        required_text(self.query_id, "query_id")
        validate_collection(self.collection)
        required_text(self.text, "query")
        if not isinstance(self.strategy, Strategy):
            raise ContractError("invalid retrieval strategy")
        count(self.limit, "limit", 1)
        if self.limit > self.budget.max_candidates:
            raise ContractError("query limit exceeds candidate budget")


@dataclass(frozen=True, slots=True)
class Diagnostic:
    code: ErrorCode
    component: str
    retryable: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.code, ErrorCode) or type(self.retryable) is not bool:
            raise ContractError("invalid diagnostic")
        required_text(self.component, "component")


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    query_id: str
    collection: str
    state: ResultState
    evidence: tuple[Evidence, ...] = ()
    diagnostics: tuple[Diagnostic, ...] = ()

    def __post_init__(self) -> None:
        required_text(self.query_id, "query_id")
        validate_collection(self.collection)
        if not isinstance(self.state, ResultState):
            raise ContractError("invalid result state")
        if not isinstance(self.evidence, tuple) or not isinstance(self.diagnostics, tuple):
            raise ContractError("result collections must be immutable tuples")
        if any(item.source.collection != self.collection for item in self.evidence):
            raise ContractError("result contains evidence from another collection")
        if len({item.id for item in self.evidence}) != len(self.evidence):
            raise ContractError("duplicate evidence identity in one result")
        if self.state is ResultState.EMPTY and (self.evidence or self.diagnostics):
            raise ContractError("empty means complete success with no evidence or errors")
        if self.state is ResultState.COMPLETE and (not self.evidence or self.diagnostics):
            raise ContractError("complete needs evidence and no failure diagnostics")
        if self.state is ResultState.PARTIAL and not self.diagnostics:
            raise ContractError("partial result must explain its degraded state")


@dataclass(frozen=True, slots=True)
class StoreWrite:
    store: str
    state: WriteState
    diagnostic: Diagnostic | None = None

    def __post_init__(self) -> None:
        required_text(self.store, "store")
        if not isinstance(self.state, WriteState):
            raise ContractError("invalid write state")
        if self.state in (WriteState.FAILED, WriteState.UNKNOWN) and self.diagnostic is None:
            raise ContractError("failed or uncertain writes require a diagnostic")


@dataclass(frozen=True, slots=True)
class IngestionReceipt:
    revision: SourceRevision
    required_stores: frozenset[str]
    writes: tuple[StoreWrite, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.writes, tuple) or not self.writes:
            raise ContractError("receipt must name required store writes")
        if len({item.store for item in self.writes}) != len(self.writes):
            raise ContractError("duplicate store in receipt")
        if not isinstance(self.required_stores, frozenset) or not self.required_stores:
            raise ContractError("required stores must be a non-empty frozenset")
        if {item.store for item in self.writes} != self.required_stores:
            raise ContractError("receipt must include every required store exactly once")

    @property
    def ready_to_publish(self) -> bool:
        return all(item.state is WriteState.COMPLETE for item in self.writes)


@dataclass(frozen=True, slots=True)
class Capabilities:
    strategies: frozenset[Strategy]
    validity_time: bool = False
    recorded_time: bool = False
    paths: bool = False
    cancellation: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.strategies, frozenset) or any(
            not isinstance(strategy, Strategy) or strategy is Strategy.AUTO
            for strategy in self.strategies
        ):
            raise ContractError("capabilities must name concrete strategies in a frozenset")
        if any(
            type(value) is not bool
            for value in (self.validity_time, self.recorded_time, self.paths, self.cancellation)
        ):
            raise ContractError("capability flags must be boolean")


@dataclass(frozen=True, slots=True)
class PlanStep:
    id: str
    strategy: Strategy
    query: str
    depends_on: tuple[str, ...] = ()
    timeout_seconds: float = 30.0
    fallback_for: str | None = None
    fallback_on: tuple[ErrorCode, ...] = (
        ErrorCode.NOT_FOUND,
        ErrorCode.UNSUPPORTED,
        ErrorCode.TIMEOUT,
        ErrorCode.BACKEND_FAILURE,
    )

    def __post_init__(self) -> None:
        required_text(self.id, "step id")
        required_text(self.query, "step query")
        if re.fullmatch(r"[A-Za-z0-9_-]{1,64}", self.id) is None:
            raise ContractError("step id must be a bounded identifier")
        if not self.query.strip() or len(self.query.encode("utf-8")) > 65_536:
            raise ContractError("step query is empty or too large")
        if (
            isinstance(self.timeout_seconds, bool)
            or not isinstance(self.timeout_seconds, (int, float))
            or not math.isfinite(self.timeout_seconds)
            or self.timeout_seconds <= 0
        ):
            raise ContractError("step timeout must be finite and positive")
        if not isinstance(self.strategy, Strategy) or self.strategy is Strategy.AUTO:
            raise ContractError("plan step must select a concrete strategy")
        if not isinstance(self.depends_on, tuple):
            raise ContractError("step dependencies must be an immutable tuple")
        for identifier in self.depends_on:
            required_text(identifier, "dependency id")
        if len(set(self.depends_on)) != len(self.depends_on) or self.id in self.depends_on:
            raise ContractError("step dependencies must be unique and exclude itself")
        if self.fallback_for is not None and self.depends_on != (self.fallback_for,):
            raise ContractError("a fallback must depend only on its primary step")
        if (
            not isinstance(self.fallback_on, tuple)
            or not self.fallback_on
            or any(not isinstance(code, ErrorCode) for code in self.fallback_on)
        ):
            raise ContractError("fallback codes must be a non-empty immutable tuple")


@dataclass(frozen=True, slots=True)
class ExecutionPlan:
    query: Query
    steps: tuple[PlanStep, ...]
    reason: str = "manual"

    def __post_init__(self) -> None:
        if not isinstance(self.steps, tuple) or not self.steps:
            raise ContractError("plan must contain steps")
        if len(self.steps) > min(
            32,
            self.query.budget.max_calls,
            self.query.budget.max_candidates,
            self.query.budget.max_tokens,
            self.query.budget.max_nodes,
        ):
            raise ContractError("plan exceeds a minimum per-step resource quota")
        identifiers = {step.id for step in self.steps}
        if len(identifiers) != len(self.steps):
            raise ContractError("plan has duplicate step ids")
        if any(not set(step.depends_on) <= identifiers for step in self.steps):
            raise ContractError("plan references a missing dependency")
        if (
            sum(step.fallback_for is not None for step in self.steps)
            > self.query.budget.max_retries
        ):
            raise ContractError("plan fallback count exceeds retry budget")
        by_id = {step.id: step for step in self.steps}
        if any(step.fallback_for and by_id[step.fallback_for].fallback_for for step in self.steps):
            raise ContractError("fallback chains are not supported")
        try:
            tuple(TopologicalSorter({s.id: s.depends_on for s in self.steps}).static_order())
        except CycleError as error:
            raise ContractError("execution plan contains a cycle") from error
        if self.reason not in {
            "manual",
            "explicit_override",
            "temporal_cutoff",
            "path_endpoints",
            "relational",
            "hybrid",
            "lexical",
            "semantic",
        }:
            raise ContractError("unknown planning reason")


@dataclass(frozen=True, slots=True)
class ExtractionWarning:
    code: str
    source: SourceRef

    def __post_init__(self) -> None:
        required_text(self.code, "warning code")


@dataclass(frozen=True, slots=True)
class ExtractionResult:
    entities: tuple[Entity, ...]
    assertions: tuple[Assertion, ...]
    warnings: tuple[ExtractionWarning, ...] = ()

    def __post_init__(self) -> None:
        if not all(
            isinstance(items, tuple) for items in (self.entities, self.assertions, self.warnings)
        ):
            raise ContractError("extraction result collections must be immutable tuples")


@dataclass(frozen=True, slots=True)
class Answer:
    query_id: str
    text: str
    evidence_ids: tuple[str, ...]
    abstained: bool
    reason: str | None = None

    def __post_init__(self) -> None:
        required_text(self.query_id, "query_id")
        required_text(self.text, "answer")
        if len(self.text.encode("utf-8")) > 65_536:
            raise ContractError("answer exceeds 64 KiB")
        if type(self.abstained) is not bool or not isinstance(self.evidence_ids, tuple):
            raise ContractError("invalid answer fields")
        for identifier in self.evidence_ids:
            validate_id(identifier, "evidence")
        if len(set(self.evidence_ids)) != len(self.evidence_ids):
            raise ContractError("answer citation identities must be unique")
        if self.abstained:
            if self.evidence_ids:
                raise ContractError("abstention cannot contain affirmative citations")
            if self.reason is None:
                raise ContractError("abstention requires a reason")
            required_text(self.reason, "abstention reason")
        elif not self.evidence_ids:
            raise ContractError("an answer requires cited evidence")
        elif self.reason is not None:
            raise ContractError("an affirmative answer has no abstention reason")
