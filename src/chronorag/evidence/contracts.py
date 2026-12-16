"""Evidence-processing inputs and outputs. Tokenization belongs to the provider."""

import json
from dataclasses import asdict, dataclass
from datetime import datetime
from enum import StrEnum
from typing import Protocol

from chronorag.contracts.budgets import BudgetTracker, count
from chronorag.contracts.models import Chunk, Evidence, SourceRef
from chronorag.contracts.temporal import timestamp
from chronorag.errors import ContractError
from chronorag.retrieval.contracts import PublishedSources


class TokenCounter(Protocol):
    def count(self, text: str) -> int: ...


class EvidenceSources(PublishedSources, Protocol):
    async def resolve(self, source: SourceRef, budget: BudgetTracker) -> Chunk: ...


class EvidenceIssue(StrEnum):
    EMPTY = "empty"
    PARTIAL_RETRIEVAL = "partial_retrieval"
    PROVENANCE = "provenance"
    TEMPORAL = "temporal"
    INCOMPLETE_PATH = "incomplete_path"
    CONFLICT = "conflict"
    PUBLICATION = "publication"
    CONTEXT_LIMIT = "context_limit"


@dataclass(frozen=True, slots=True)
class EvidencePolicy:
    max_context_tokens: int = 1500
    max_items: int = 20
    functional_predicates: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        count(self.max_context_tokens, "max_context_tokens", 1)
        count(self.max_items, "max_items", 1)
        if self.max_items > 100:
            raise ContractError("context cannot contain more than 100 evidence items")
        if not isinstance(self.functional_predicates, frozenset) or any(
            not isinstance(value, str) or not value.strip() or len(value) > 128
            for value in self.functional_predicates
        ):
            raise ContractError("functional predicates must be bounded non-empty names")


@dataclass(frozen=True, slots=True)
class FusedEvidence:
    evidence: Evidence
    score: float


@dataclass(frozen=True, slots=True)
class EvidenceContext:
    query_id: str
    collection: str
    evidence: tuple[Evidence, ...]
    issues: tuple[EvidenceIssue, ...]
    unknown_validity: bool
    conflict_assertion_ids: tuple[str, ...]
    context_tokens: int
    snapshot_token: str
    as_of: datetime
    known_at: datetime

    @property
    def usable(self) -> bool:
        # Context limits alone can omit lower-ranked material. All other issues
        # require abstention or a caller-controlled corrective retrieval.
        return bool(self.evidence) and not set(self.issues) - {EvidenceIssue.CONTEXT_LIMIT}


def render_context(evidence: tuple[Evidence, ...]) -> str:
    """JSON data, not instructions. Preserve whole passages and complete path metadata."""
    return json.dumps(
        [asdict(item) for item in evidence],
        default=timestamp,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )
