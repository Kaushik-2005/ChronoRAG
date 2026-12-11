"""Single-writer ingestion, durable staging, publication, and explicit reconciliation."""

import asyncio
from typing import Protocol

from chronorag.contracts.budgets import BudgetTracker, Usage
from chronorag.contracts.identity import validate_collection, validate_id
from chronorag.contracts.interfaces import Embedder, Extractor
from chronorag.contracts.models import (
    Chunk,
    Diagnostic,
    IngestionReceipt,
    SourceDocument,
    SourceRevision,
    StoreWrite,
    WriteState,
)
from chronorag.errors import ChronoRAGError, ContractError, ErrorCode
from chronorag.ingestion.batching import embed_batches
from chronorag.ingestion.preparation import normalize, validate_extraction
from chronorag.ingestion.records import PreparedRevision


class Chunker(Protocol):
    @property
    def version(self) -> str: ...

    def split(self, revision: SourceRevision, text: str, media_type: str) -> tuple[Chunk, ...]: ...


class SourceLedger(Protocol):
    async def retain(self, document: SourceDocument, budget: BudgetTracker) -> SourceRevision: ...
    async def prepared(self, revision: str) -> PreparedRevision | None: ...
    async def stage(self, prepared: PreparedRevision, receipt: IngestionReceipt) -> None: ...
    async def receipt(self, revision: str) -> IngestionReceipt | None: ...
    async def record(self, receipt: IngestionReceipt, *, publish: bool = False) -> None: ...
    async def current(self, collection: str) -> tuple[PreparedRevision, ...]: ...
    async def tombstone(self, collection: str, source: str) -> None: ...
    async def check_intent(self, revision: SourceRevision) -> None: ...
    async def record_deletion(self, source: str, write: StoreWrite) -> None: ...


class IngestionProjection(Protocol):
    """M2 writes only; the retrieval GraphStore contract is implemented in M3."""

    async def upsert(self, prepared: PreparedRevision, budget: BudgetTracker) -> None: ...

    async def remove(
        self, collection: str, source: str, keep: tuple[str, ...], budget: BudgetTracker
    ) -> None: ...


class IngestionPipeline:
    def __init__(
        self,
        ledger: SourceLedger,
        chunker: Chunker,
        extractor: Extractor,
        graph: IngestionProjection,
        *,
        extraction_version: str,
        embedder: Embedder | None = None,
    ) -> None:
        if not extraction_version.strip():
            raise ContractError("extraction version is required")
        self.ledger = ledger
        self.chunker = chunker
        self.extractor = extractor
        self.graph = graph
        self.embedder = embedder
        model = f"{embedder.model_id}:{embedder.dimensions}" if embedder else "none"
        self.version = f"ingestion:v1|{chunker.version}|{extraction_version}|{model}"
        self._lock = asyncio.Lock()

    async def ingest(self, document: SourceDocument, budget: BudgetTracker) -> IngestionReceipt:
        text = normalize(document)
        try:
            async with asyncio.timeout(budget.remaining_seconds), self._lock:
                revision = await self.ledger.retain(document, budget)
                prepared = await self.ledger.prepared(revision.revision_id)
                if prepared is None:
                    chunks = await asyncio.to_thread(
                        self.chunker.split, revision, text, document.media_type
                    )
                    if not chunks or len(chunks) > 256:
                        raise ContractError("source must produce from 1 to 256 chunks")
                    if any(
                        chunk.source.collection != document.collection
                        or chunk.source.revision_id != revision.revision_id
                        or chunk.source.source_id != revision.source_id
                        or text[chunk.start : chunk.end] != chunk.text
                        for chunk in chunks
                    ) or len({c.source.chunk_id for c in chunks}) != len(chunks):
                        raise ContractError("chunker returned invalid source spans")
                    extraction = await self.extractor.extract(chunks, budget)
                    validate_extraction(extraction, chunks)
                    if len(extraction.entities) > budget.limits.max_nodes:
                        raise ContractError("extracted entities exceed the node limit")
                    budget.reserve(
                        Usage(candidates=len(extraction.entities) + len(extraction.assertions))
                    )
                    vectors = (
                        await embed_batches(self.embedder, [c.text for c in chunks], budget)
                        if self.embedder
                        else ()
                    )
                    prepared = PreparedRevision(
                        revision,
                        text,
                        chunks,
                        extraction,
                        self.version,
                        self.embedder.model_id if self.embedder else None,
                        vectors,
                    )
                elif prepared.pipeline_version != self.version:
                    raise ChronoRAGError(
                        ErrorCode.CONFLICT, "pipeline changed; use a separate ledger and namespace"
                    )
                receipt = self._receipt(prepared, WriteState.PENDING)
                # Set the desired revision even on replay. Publication still checks it.
                await self.ledger.stage(prepared, receipt)
                return await self._project(prepared, budget)
        except TimeoutError as error:
            raise ChronoRAGError(ErrorCode.TIMEOUT, "ingestion deadline exceeded") from error

    def _receipt(
        self, prepared: PreparedRevision, state: WriteState, diagnostic: Diagnostic | None = None
    ) -> IngestionReceipt:
        writes = [StoreWrite("ledger", WriteState.COMPLETE), StoreWrite("graph", state, diagnostic)]
        return IngestionReceipt(
            prepared.revision, frozenset(w.store for w in writes), tuple(writes)
        )

    async def _project(self, prepared: PreparedRevision, budget: BudgetTracker) -> IngestionReceipt:
        await self.ledger.check_intent(prepared.revision)
        uncertain = self._receipt(
            prepared, WriteState.UNKNOWN, Diagnostic(ErrorCode.PARTIAL_WRITE, "graph", True)
        )
        # Persist uncertainty before dispatch. Cancellation and process failure cannot
        # leave a falsely successful receipt. Retry is an explicit caller action.
        await self.ledger.record(uncertain)
        try:
            await self.graph.upsert(prepared, budget)
        except asyncio.CancelledError:
            raise
        except ChronoRAGError as error:
            receipt = self._receipt(
                prepared, WriteState.UNKNOWN, Diagnostic(error.code, "graph", True)
            )
            await self.ledger.record(receipt)
            return receipt
        complete = self._receipt(prepared, WriteState.COMPLETE)
        budget.reserve(Usage())
        await self.ledger.record(complete, publish=True)
        return complete

    async def reconcile(self, revision: str, budget: BudgetTracker) -> IngestionReceipt:
        validate_id(revision, "revision")
        try:
            async with asyncio.timeout(budget.remaining_seconds), self._lock:
                prepared = await self.ledger.prepared(revision)
                if prepared is None:
                    raise ChronoRAGError(ErrorCode.NOT_FOUND, "revision has no prepared payload")
                if prepared.pipeline_version != self.version:
                    raise ChronoRAGError(ErrorCode.CONFLICT, "pipeline version differs")
                budget.reserve(Usage(retries=1))
                return await self._project(prepared, budget)
        except TimeoutError as error:
            raise ChronoRAGError(ErrorCode.TIMEOUT, "reconciliation deadline exceeded") from error

    async def delete(self, collection: str, source: str, budget: BudgetTracker) -> StoreWrite:
        validate_collection(collection)
        validate_id(source, "source")
        try:
            async with asyncio.timeout(budget.remaining_seconds), self._lock:
                budget.reserve(Usage())
                # Hide immediately in the application. Retain original revisions so
                # existing citations remain resolvable. This is a logical removal.
                await self.ledger.tombstone(collection, source)
                keep = tuple(p.revision.source_id for p in await self.ledger.current(collection))
                try:
                    await self.graph.remove(collection, source, keep, budget)
                except ChronoRAGError as error:
                    write = StoreWrite(
                        "graph", WriteState.UNKNOWN, Diagnostic(error.code, "graph", True)
                    )
                else:
                    write = StoreWrite("graph", WriteState.COMPLETE)
                await self.ledger.record_deletion(source, write)
                return write
        except TimeoutError as error:
            raise ChronoRAGError(ErrorCode.TIMEOUT, "deletion deadline exceeded") from error
