"""Bounded benchmark data and execution boundaries. Gold labels stay in the runner."""

import math
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Protocol

from chronorag.contracts.budgets import BudgetTracker, ExecutionBudget, count
from chronorag.contracts.models import Chunk, Query, RetrievalResult, SourceRef, Strategy
from chronorag.contracts.temporal import Validity, utc
from chronorag.errors import ContractError
from chronorag.generation.contracts import AnswerResult, GenerationPolicy
from chronorag.observability.answers import AnswerTrace
from chronorag.observability.traces import ExecutionTrace


def identifier(value: str) -> None:
    if not isinstance(value, str) or re.fullmatch(r"[A-Za-z0-9_.:@-]{1,160}", value) is None:
        raise ContractError("benchmark IDs must be bounded ASCII identifiers")


@dataclass(frozen=True, slots=True)
class Fact:
    subject: str
    predicate: str
    object: str
    validity: Validity

    def __post_init__(self) -> None:
        for value in (self.subject, self.object):
            if not isinstance(value, str) or not value.strip() or len(value) > 128:
                raise ContractError("invalid benchmark entity name")
        if re.fullmatch(r"[A-Z][A-Z0-9_]{0,63}", self.predicate) is None:
            raise ContractError("benchmark predicates must be canonical uppercase names")


@dataclass(frozen=True, slots=True)
class Document:
    id: str
    revision: str
    text: str
    facts: tuple[Fact, ...] = ()
    deleted: bool = False

    @property
    def key(self) -> str:
        return f"{self.id}@{self.revision}"

    def __post_init__(self) -> None:
        identifier(self.id)
        identifier(self.revision)
        if (
            type(self.deleted) is not bool
            or not isinstance(self.facts, tuple)
            or len(self.facts) > 1000
        ):
            raise ContractError("invalid benchmark document fields")
        if (
            not isinstance(self.text, str)
            or len(self.text.encode("utf-8")) > 1_048_576
            or (not self.deleted and not self.text.strip())
        ):
            raise ContractError("benchmark document is empty or exceeds 1 MiB")
        if self.deleted and (self.text or self.facts):
            raise ContractError("deletion events contain no new text or facts")


@dataclass(frozen=True, slots=True)
class Corpus:
    id: str
    documents: tuple[Document, ...]
    annotated: bool = False

    def __post_init__(self) -> None:
        identifier(self.id)
        if not isinstance(self.documents, tuple) or not 1 <= len(self.documents) <= 100:
            raise ContractError("a benchmark corpus permits one through 100 revision events")
        if len({d.key for d in self.documents}) != len(self.documents):
            raise ContractError("duplicate benchmark revision")
        if sum(len(d.text.encode("utf-8")) for d in self.documents) > 10_485_760:
            raise ContractError("benchmark corpus text exceeds 10 MiB")
        seen: set[str] = set()
        for document in self.documents:
            if document.deleted and document.id not in seen:
                raise ContractError("a deletion must follow its source publication")
            seen.add(document.id)
        if type(self.annotated) is not bool or (
            not self.annotated and any(d.facts for d in self.documents)
        ):
            raise ContractError("typed fixture facts require an explicitly annotated corpus")


@dataclass(frozen=True, slots=True)
class Case:
    id: str
    corpus: str
    split: str
    question: str
    relevance: tuple[tuple[str, int], ...]
    answers: tuple[str, ...] = ()
    should_abstain: bool | None = None
    as_of: datetime | None = None
    known_at: datetime | None = None
    known_after: str | None = None
    start: str | None = None
    end: str | None = None

    @property
    def cohort(self) -> str:
        return (
            "temporal"
            if self.as_of or self.known_at or self.known_after
            else ("path" if self.start is not None else "current")
        )

    def __post_init__(self) -> None:
        identifier(self.id)
        identifier(self.corpus)
        if self.split not in {"dev", "test"}:
            raise ContractError("benchmark split must be dev or test")
        if (
            not isinstance(self.question, str)
            or not self.question.strip()
            or len(self.question.encode("utf-8")) > 65_536
        ):
            raise ContractError("invalid benchmark question")
        if not isinstance(self.relevance, tuple) or len({key for key, _ in self.relevance}) != len(
            self.relevance
        ):
            raise ContractError("relevance labels must have unique document revision IDs")
        for key, grade in self.relevance:
            identifier(key)
            count(grade, "relevance_grade")
            if grade > 3:
                raise ContractError("relevance grades must be between zero and three")
        if not isinstance(self.answers, tuple) or any(
            not isinstance(a, str) or not a.strip() or len(a) > 8192 for a in self.answers
        ):
            raise ContractError("invalid reference answers")
        if self.should_abstain is not None and type(self.should_abstain) is not bool:
            raise ContractError("abstention labels must be boolean or unknown")
        if (self.start is None) != (self.end is None):
            raise ContractError("benchmark path endpoints must be paired")
        for endpoint in (self.start, self.end):
            if endpoint is not None and (
                not isinstance(endpoint, str) or not endpoint.strip() or len(endpoint) > 128
            ):
                raise ContractError("invalid named path endpoint")
        if self.known_after is not None and self.known_at is not None:
            raise ContractError("use a timestamp or a publication checkpoint, not both")
        for name in ("as_of", "known_at"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, utc(value))


@dataclass(frozen=True, slots=True)
class Dataset:
    name: str
    version: str
    sha256: str
    license: str
    source: str
    corpora: tuple[Corpus, ...]
    cases: tuple[Case, ...]
    oracle: bool = False
    label_scope: str = "document_revision"

    def __post_init__(self) -> None:
        identifier(self.name)
        if not self.version.strip() or re.fullmatch(r"[0-9a-f]{64}", self.sha256) is None:
            raise ContractError("dataset version and SHA-256 are required")
        if (
            not self.license.strip()
            or not self.source.strip()
            or self.label_scope not in {"document_revision", "support_only"}
        ):
            raise ContractError("dataset provenance and label scope are required")
        if not 1 <= len(self.corpora) <= 16 or not 1 <= len(self.cases) <= 100:
            raise ContractError("dataset exceeds 16 corpora or 100 queries")
        corpora = {c.id: c for c in self.corpora}
        if len(corpora) != len(self.corpora) or len({q.id for q in self.cases}) != len(self.cases):
            raise ContractError("duplicate corpus or query identity")
        questions: dict[tuple[str, str, str], str] = {}
        for case in self.cases:
            if case.corpus not in corpora:
                raise ContractError("query references a missing corpus")
            corpus = corpora[case.corpus]
            keys = {d.key for d in corpus.documents if not d.deleted}
            if not {key for key, _ in case.relevance} <= keys:
                raise ContractError("gold labels reference documents outside the frozen corpus")
            if case.known_after is not None and case.known_after not in {
                d.key for d in corpus.documents
            }:
                raise ContractError("unknown publication checkpoint")
            key = (
                " ".join(case.question.casefold().split()),
                str(case.as_of),
                str(case.known_at or case.known_after),
            )
            if key in questions and questions[key] != case.split:
                raise ContractError(
                    "duplicate question/cutoffs leak across development and test splits"
                )
            questions[key] = case.split


@dataclass(frozen=True, slots=True)
class Condition:
    id: str
    strategy: Strategy
    depth: int = 2
    temporal_policy: str = "preserve"
    fallback: bool = False
    corrections: int = 0

    def __post_init__(self) -> None:
        identifier(self.id)
        if not isinstance(self.strategy, Strategy) or self.temporal_policy not in {
            "preserve",
            "drop",
        }:
            raise ContractError("invalid benchmark strategy or temporal policy")
        count(self.depth, "depth", 1)
        count(self.corrections, "corrections")
        if self.depth > 4 or self.corrections > 2 or type(self.fallback) is not bool:
            raise ContractError("invalid benchmark condition limits")


@dataclass(frozen=True, slots=True)
class EvaluationConfig:
    config_sha256: str
    dataset_path: Path
    dataset_sha256: str
    dataset_format: str
    dataset_version: str
    dataset_variant: str
    case_ids: tuple[str, ...]
    output: Path
    split: str
    mode: str
    seed: int
    repeats: int
    k: int
    max_seconds: float
    conditions: tuple[Condition, ...]
    budget: ExecutionBudget = field(default_factory=lambda: ExecutionBudget(max_tokens=10000))
    generation: GenerationPolicy = field(default_factory=GenerationPolicy)
    functional_predicates: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.dataset_format not in {"chronorag", "hotpotqa", "longmemeval"} or self.mode not in {
            "retrieval",
            "answer",
        }:
            raise ContractError("unsupported evaluation dataset format or mode")
        if self.split not in {"dev", "test"} or not 1 <= len(self.conditions) <= 16:
            raise ContractError("invalid evaluation split or condition count")
        if len({c.id for c in self.conditions}) != len(self.conditions):
            raise ContractError("benchmark condition IDs must be unique")
        for name in ("seed", "repeats", "k"):
            count(getattr(self, name), name, 0 if name == "seed" else 1)
        if self.seed > 2**32 - 1 or self.repeats > 10 or self.k > 100:
            raise ContractError("evaluation seed, repeats or rank cutoff exceeds the limit")
        if (
            isinstance(self.max_seconds, bool)
            or not math.isfinite(self.max_seconds)
            or not 1 <= self.max_seconds <= 3600
        ):
            raise ContractError("evaluation deadline must be one through 3600 seconds")
        if self.k > self.budget.max_candidates or any(
            c.depth > self.budget.max_depth for c in self.conditions
        ):
            raise ContractError("evaluation condition exceeds the shared budget")
        if self.mode == "retrieval" and any(c.corrections for c in self.conditions):
            raise ContractError("corrective retrieval ablation requires answer mode")
        if len(set(self.case_ids)) != len(self.case_ids):
            raise ContractError("duplicate selected query ID")
        for name in ("config_sha256", "dataset_sha256"):
            if re.fullmatch(r"[0-9a-f]{64}", getattr(self, name)) is None:
                raise ContractError("evaluation fingerprints must be SHA-256 strings")
        ceilings = {
            "timeout_seconds": 300,
            "max_calls": 256,
            "max_candidates": 5000,
            "max_tokens": 200000,
            "max_nodes": 5000,
            "max_concurrency": 8,
            "max_depth": 4,
            "max_retries": 2,
        }
        if any(getattr(self.budget, key) > value for key, value in ceilings.items()):
            raise ContractError("evaluation per-query budget exceeds the safety ceiling")


@dataclass(frozen=True, slots=True)
class PreparedCorpus:
    collection: str
    revisions: tuple[tuple[str, str], ...]
    checkpoints: tuple[tuple[str, datetime], ...]


class EvaluationBackend(Protocol):
    @property
    def prepared(self) -> PreparedCorpus: ...
    async def execute(
        self,
        query: Query,
        budget: BudgetTracker,
        condition: Condition,
        start: str | None,
        end: str | None,
    ) -> RetrievalResult | AnswerResult: ...
    async def resolve(self, source: SourceRef, budget: BudgetTracker) -> Chunk: ...
    async def trace(self, query_id: str) -> ExecutionTrace | AnswerTrace: ...
    async def close(self) -> None: ...


class BackendFactory(Protocol):
    async def create(
        self, corpus: Corpus, directory: Path, config: EvaluationConfig
    ) -> EvaluationBackend: ...
