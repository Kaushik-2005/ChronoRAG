"""Application-owned read boundaries. No vendor types cross these protocols."""

from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

from chronorag.contracts.budgets import BudgetTracker
from chronorag.contracts.models import Entity, SourceRef
from chronorag.ingestion.records import PreparedRevision


@dataclass(frozen=True, slots=True)
class PublishedRevision:
    prepared: PreparedRevision
    published_at: datetime


@dataclass(frozen=True, slots=True)
class SourceSnapshot:
    revisions: tuple[PublishedRevision, ...]
    token: str
    uncertain: bool = False


class PublishedSources(Protocol):
    async def snapshot(
        self, collection: str, *, known_at: datetime, history: bool = False
    ) -> SourceSnapshot: ...

    async def snapshot_token(self, collection: str) -> str: ...


@dataclass(frozen=True, slots=True)
class PassageHit:
    source_id: str
    text: str
    score: float


@dataclass(frozen=True, slots=True)
class GraphRelation:
    id: str
    subject: str
    predicate: str
    object: str


@dataclass(frozen=True, slots=True)
class GraphRead:
    relations: tuple[GraphRelation, ...]
    truncated: bool = False


@dataclass(frozen=True, slots=True)
class PathRead:
    entity_ids: tuple[str, ...]
    relations: tuple[GraphRelation, ...]
    truncated: bool = False


class GraphReader(Protocol):
    @property
    def collection(self) -> str: ...

    async def search(
        self,
        text: str,
        *,
        limit: int,
        as_of: datetime,
        known_at: datetime,
        budget: BudgetTracker,
    ) -> tuple[PassageHit, ...]: ...

    async def retrieve(
        self,
        text: str,
        *,
        depth: int,
        limit: int,
        as_of: datetime,
        known_at: datetime,
        budget: BudgetTracker,
    ) -> GraphRead: ...

    async def find_path(
        self,
        start: Entity,
        end: Entity,
        *,
        depth: int,
        as_of: datetime,
        known_at: datetime,
        budget: BudgetTracker,
    ) -> PathRead: ...


@dataclass(frozen=True, slots=True)
class VectorPoint:
    source: SourceRef
    vector: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class VectorHit:
    source: SourceRef
    score: float


class VectorSearch(Protocol):
    async def search(
        self,
        points: tuple[VectorPoint, ...],
        query: tuple[float, ...],
        *,
        limit: int,
        budget: BudgetTracker,
    ) -> tuple[VectorHit, ...]: ...
