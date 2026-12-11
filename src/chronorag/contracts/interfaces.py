"""Application-owned async interfaces, not upstream SDK signatures.

Calls share the caller's budget tracker. Implementations reserve before work and propagate
asyncio.CancelledError. Unsupported operations raise ChronoRAGError(UNSUPPORTED, ...).
No implementation is supplied in M1.
"""

from collections.abc import Sequence
from typing import Protocol

from chronorag.contracts.budgets import BudgetTracker
from chronorag.contracts.models import (
    Answer,
    Assertion,
    Capabilities,
    Chunk,
    Entity,
    Evidence,
    ExecutionPlan,
    ExtractionResult,
    IngestionReceipt,
    Query,
    RetrievalResult,
    SourceDocument,
    SourceRef,
    SourceRevision,
    StoreWrite,
)


class Ingestor(Protocol):
    async def ingest(self, document: SourceDocument, budget: BudgetTracker) -> IngestionReceipt: ...


class SourceStore(Protocol):
    async def resolve(self, source: SourceRef, budget: BudgetTracker) -> Chunk: ...

    async def retain(self, document: SourceDocument, budget: BudgetTracker) -> SourceRevision: ...


class Extractor(Protocol):
    async def extract(
        self, chunks: Sequence[Chunk], budget: BudgetTracker
    ) -> ExtractionResult: ...


class Embedder(Protocol):
    @property
    def model_id(self) -> str: ...

    @property
    def dimensions(self) -> int: ...

    async def embed(
        self, texts: Sequence[str], budget: BudgetTracker
    ) -> tuple[tuple[float, ...], ...]: ...


class GraphStore(Protocol):
    @property
    def capabilities(self) -> Capabilities: ...

    async def upsert(
        self,
        revision: SourceRevision,
        entities: Sequence[Entity],
        assertions: Sequence[Assertion],
        budget: BudgetTracker,
    ) -> StoreWrite: ...

    async def retrieve(self, query: Query, budget: BudgetTracker) -> RetrievalResult: ...

    async def close(self) -> None: ...


class Retriever(Protocol):
    @property
    def capabilities(self) -> Capabilities: ...

    async def retrieve(self, query: Query, budget: BudgetTracker) -> RetrievalResult: ...


class Reranker(Protocol):
    async def rank(
        self, query: Query, evidence: Sequence[Evidence], budget: BudgetTracker
    ) -> tuple[Evidence, ...]: ...


class Planner(Protocol):
    async def plan(self, query: Query, budget: BudgetTracker) -> ExecutionPlan: ...


class Generator(Protocol):
    async def generate(
        self, query: Query, evidence: Sequence[Evidence], budget: BudgetTracker
    ) -> Answer: ...
