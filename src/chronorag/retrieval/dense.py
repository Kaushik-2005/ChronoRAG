"""Independent dense passage retrieval and the fixed M3 hybrid baseline.

The small rank-fusion rule is needed for this baseline. General evidence fusion,
reranking, context selection and corrective retrieval remain M5 work.
"""

import asyncio
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime

from chronorag.contracts.budgets import BudgetTracker
from chronorag.contracts.identity import stable_id
from chronorag.contracts.interfaces import Embedder, Retriever
from chronorag.contracts.models import (
    Capabilities,
    Diagnostic,
    Evidence,
    Query,
    ResultState,
    RetrievalResult,
    Strategy,
)
from chronorag.contracts.temporal import Validity
from chronorag.errors import BudgetExceeded, ChronoRAGError, ContractError, ErrorCode
from chronorag.ingestion.batching import embed_batches
from chronorag.retrieval.contracts import PublishedSources, VectorPoint, VectorSearch
from chronorag.retrieval.engines import finish, query_times


class DenseRetriever:
    capabilities = Capabilities(frozenset({Strategy.DENSE}))

    def __init__(
        self,
        sources: PublishedSources,
        embedder: Embedder,
        index: VectorSearch,
        *,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.sources, self.embedder, self.index = sources, embedder, index
        self._clock = clock or (lambda: datetime.now(UTC))

    async def retrieve(self, query: Query, budget: BudgetTracker) -> RetrievalResult:
        if query.strategy is not Strategy.DENSE:
            raise ChronoRAGError(ErrorCode.UNSUPPORTED, "this retriever supports dense queries")
        if query.temporal.as_of is not None or query.temporal.known_at is not None:
            raise ChronoRAGError(
                ErrorCode.UNSUPPORTED, "dense historical retrieval is not supported"
            )
        _, known_at = query_times(query, budget, self._clock())
        try:
            async with asyncio.timeout(budget.remaining_seconds):
                snapshot = await self.sources.snapshot(query.collection, known_at=known_at)
                chunks = [(c, r) for r in snapshot.revisions for c in r.prepared.chunks]
                if len(chunks) > 128:
                    raise BudgetExceeded("dense_corpus_chunks")
                if len(chunks) > budget.limits.max_candidates - budget.usage.candidates:
                    raise BudgetExceeded("candidates")
                if not chunks:
                    return await finish(query, self.sources, snapshot, (), [])
                # Build a fresh, isolated index of only this published snapshot. No
                # stale points survive an update or deletion, and no ledger is rewritten.
                vectors = await embed_batches(self.embedder, [c.text for c, _ in chunks], budget)
                query_vector = (await embed_batches(self.embedder, [query.text], budget))[0]
                points = tuple(
                    VectorPoint(c.source, v) for (c, _), v in zip(chunks, vectors, strict=True)
                )
                hits = await self.index.search(
                    points, query_vector, limit=query.limit, budget=budget
                )
                if len(hits) > query.limit:
                    raise ContractError("dense backend exceeded the candidate limit")
                lookup = {c.source: (c, r) for c, r in chunks}
                evidence = []
                diagnostics = []
                for hit in sorted(hits, key=lambda h: (-h.score, h.source.chunk_id)):
                    if hit.source not in lookup:
                        diagnostics.append(Diagnostic(ErrorCode.NOT_FOUND, "dense_provenance"))
                        continue
                    chunk, revision = lookup[hit.source]
                    evidence.append(
                        Evidence(
                            stable_id("evidence", chunk.source.chunk_id, "passage"),
                            chunk.source,
                            chunk.text,
                            Strategy.DENSE,
                            1,
                            Validity(),
                            revision.published_at,
                            score=hit.score,
                        )
                    )
                return await finish(query, self.sources, snapshot, evidence, diagnostics)
        except TimeoutError as error:
            raise ChronoRAGError(ErrorCode.TIMEOUT, "dense retrieval timed out") from error


class HybridRetriever:
    """Equal-weight reciprocal rank fusion over lexical and dense passage results.

    The constant is fixed at 60. Raw scores are never compared across backends.
    Both branches are required. Failures are exposed; no strategy is substituted.
    """

    capabilities = Capabilities(frozenset({Strategy.HYBRID}))

    def __init__(self, lexical: Retriever, dense: Retriever, sources: PublishedSources) -> None:
        self.lexical, self.dense, self.sources = lexical, dense, sources

    async def retrieve(self, query: Query, budget: BudgetTracker) -> RetrievalResult:
        if query.strategy is not Strategy.HYBRID:
            raise ChronoRAGError(ErrorCode.UNSUPPORTED, "this retriever supports hybrid queries")
        if query.temporal.as_of is not None or query.temporal.known_at is not None:
            raise ChronoRAGError(
                ErrorCode.UNSUPPORTED, "hybrid historical retrieval is not supported"
            )
        query_times(query, budget, datetime.now(UTC))
        try:
            async with asyncio.timeout(budget.remaining_seconds):
                token = await self.sources.snapshot_token(query.collection)
                lexical = await self.lexical.retrieve(
                    replace(query, strategy=Strategy.LEXICAL), budget
                )
                dense = await self.dense.retrieve(replace(query, strategy=Strategy.DENSE), budget)
                scores: dict[str, float] = {}
                items: dict[str, Evidence] = {}
                for result in (lexical, dense):
                    for item in result.evidence:
                        if item.source.collection != query.collection:
                            raise ContractError("hybrid branch escaped collection scope")
                        previous = items.get(item.id)
                        if previous is not None and (
                            previous.source != item.source or previous.text != item.text
                        ):
                            raise ChronoRAGError(
                                ErrorCode.CONFLICT, "inconsistent passage identity"
                            )
                        items.setdefault(item.id, item)
                        scores[item.id] = scores.get(item.id, 0.0) + 1.0 / (60 + item.rank)
                evidence = tuple(
                    replace(
                        items[identifier],
                        strategy=Strategy.HYBRID,
                        rank=rank,
                        score=scores[identifier],
                    )
                    for rank, identifier in enumerate(
                        sorted(scores, key=lambda key: (-scores[key], key))[: query.limit], start=1
                    )
                )
                diagnostics = [*lexical.diagnostics, *dense.diagnostics]
                if await self.sources.snapshot_token(query.collection) != token:
                    diagnostics.append(
                        Diagnostic(ErrorCode.PARTIAL_WRITE, "hybrid_publication", True)
                    )
                state = (
                    ResultState.PARTIAL
                    if diagnostics
                    else (ResultState.COMPLETE if evidence else ResultState.EMPTY)
                )
                return RetrievalResult(
                    query.query_id,
                    query.collection,
                    state,
                    evidence,
                    tuple(dict.fromkeys(diagnostics)),
                )
        except TimeoutError as error:
            raise ChronoRAGError(ErrorCode.TIMEOUT, "hybrid retrieval timed out") from error
