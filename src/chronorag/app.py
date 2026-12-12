"""Thin local composition. Core strategies remain independent of this vendor wiring."""

import asyncio
from pathlib import Path
from typing import TYPE_CHECKING

from chronorag.config import Settings
from chronorag.contracts.budgets import BudgetTracker
from chronorag.contracts.models import IngestionReceipt, Query, RetrievalResult, Strategy
from chronorag.errors import ChronoRAGError, ErrorCode
from chronorag.ingestion.preparation import read_document

if TYPE_CHECKING:
    from chronorag.adapters.selfgraph_ingestion import SelfGraphHydraDBProjection
    from chronorag.ingestion.pipeline import IngestionPipeline
    from chronorag.retrieval.dense import DenseRetriever
    from chronorag.retrieval.engines import GraphRetriever, LexicalRetriever


class Application:
    def __init__(self, settings: Settings) -> None:
        from chronorag.adapters.sqlite_sources import SQLiteSources

        self.settings = settings
        self.sources = SQLiteSources(settings.ledger)
        self._projection: SelfGraphHydraDBProjection | None = None
        self._dense: DenseRetriever | None = None
        self._components: tuple[IngestionPipeline, LexicalRetriever, GraphRetriever] | None = None

    def _graph_components(self) -> "tuple[IngestionPipeline, LexicalRetriever, GraphRetriever]":
        if self._components is not None:
            return self._components
        # Keep imports lazy: --help and invalid CLI input need no vendor extra.
        try:
            from chronorag.adapters.selfgraph_ingestion import (
                EXTRACTION_VERSION,
                SelfGraphChunker,
                SelfGraphHydraDBProjection,
                SelfGraphRegexExtractor,
            )
            from chronorag.adapters.selfgraph_retrieval import SelfGraphReader
        except ImportError as error:
            raise ChronoRAGError(
                ErrorCode.UNSUPPORTED, "install the hydradb project extra"
            ) from error
        from chronorag.ingestion.pipeline import IngestionPipeline
        from chronorag.retrieval.engines import GraphRetriever, LexicalRetriever

        if self.settings.hydradb_uri is None or not self.settings.token:
            raise ChronoRAGError(ErrorCode.INVALID_INPUT, "HydraDB URI and token are required")
        self._projection = SelfGraphHydraDBProjection(
            uri=self.settings.hydradb_uri,
            token=self.settings.token,
            collection=self.settings.collection,
            canonical_time_filters=True,
        )
        reader = SelfGraphReader(self._projection.graph, collection=self.settings.collection)
        lexical = LexicalRetriever(self.sources, reader)
        graph = GraphRetriever(self.sources, reader)
        ingestion = IngestionPipeline(
            self.sources,
            SelfGraphChunker(),
            SelfGraphRegexExtractor(),
            self._projection,
            extraction_version=EXTRACTION_VERSION,
        )
        self._components = ingestion, lexical, graph
        return self._components

    def _dense_retriever(self) -> "DenseRetriever":
        if self._dense is None:
            try:
                from chronorag.adapters.qdrant_local import QdrantLocalSearch
                from chronorag.adapters.sentence_transformers import SentenceTransformerEmbedder
            except ImportError as error:
                raise ChronoRAGError(
                    ErrorCode.UNSUPPORTED, "install the dense project extra"
                ) from error
            from chronorag.retrieval.dense import DenseRetriever

            self._dense = DenseRetriever(
                self.sources,
                SentenceTransformerEmbedder(self.settings.model_cache),
                QdrantLocalSearch(),
            )
        return self._dense

    async def ingest(
        self,
        path: Path,
        *,
        root: Path,
        revision: str,
        budget: BudgetTracker,
    ) -> IngestionReceipt:
        document = await asyncio.to_thread(
            read_document,
            path,
            root=root,
            collection=self.settings.collection,
            revision=revision,
        )
        ingestion, _, _ = self._graph_components()
        assert self._projection is not None
        await self._projection.initialize(budget)
        return await ingestion.ingest(document, budget)

    async def retrieve(
        self,
        query: Query,
        budget: BudgetTracker,
        *,
        depth: int = 2,
        start: str | None = None,
        end: str | None = None,
    ) -> RetrievalResult:
        if query.collection != self.settings.collection:
            raise ChronoRAGError(
                ErrorCode.INVALID_INPUT, "query collection differs from application"
            )
        if query.strategy is Strategy.AUTO:
            raise ChronoRAGError(ErrorCode.UNSUPPORTED, "retrieval strategy is not configured")
        if not self.settings.ledger.is_file():
            raise ChronoRAGError(ErrorCode.NOT_FOUND, "source ledger does not exist")
        if query.strategy is Strategy.DENSE:
            if start is not None or end is not None:
                raise ChronoRAGError(
                    ErrorCode.UNSUPPORTED, "dense retrieval has no graph path mode"
                )
            return await self._dense_retriever().retrieve(query, budget)
        _, lexical, graph = self._graph_components()
        if query.strategy is Strategy.LEXICAL:
            return await lexical.retrieve(query, budget)
        if query.strategy is Strategy.HYBRID:
            from chronorag.retrieval.dense import HybridRetriever

            if start is not None or end is not None:
                raise ChronoRAGError(
                    ErrorCode.UNSUPPORTED, "hybrid retrieval has no graph path mode"
                )
            return await HybridRetriever(lexical, self._dense_retriever(), self.sources).retrieve(
                query, budget
            )
        from chronorag.retrieval.engines import GraphRetriever

        retriever = GraphRetriever(self.sources, graph.reader, depth=depth)
        if start is not None and end is not None:
            return await retriever.find_path(query, start, end, budget)
        return await retriever.retrieve(query, budget)

    async def close(self) -> None:
        if self._projection is not None:
            await self._projection.close()
