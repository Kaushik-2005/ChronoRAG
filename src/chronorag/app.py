"""Thin local composition. Core strategies remain independent of this vendor wiring."""

import asyncio
import sys
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from chronorag.config import Settings
from chronorag.contracts.budgets import BudgetTracker
from chronorag.contracts.interfaces import Extractor
from chronorag.contracts.models import (
    IngestionReceipt,
    Query,
    RetrievalResult,
    SourceDocument,
    StoreWrite,
    Strategy,
)
from chronorag.errors import ChronoRAGError, ErrorCode
from chronorag.generation.contracts import AnswerResult, GenerationPolicy
from chronorag.ingestion.preparation import read_document

if TYPE_CHECKING:
    from chronorag.adapters.groq_generation import GroqCompletionProvider
    from chronorag.adapters.selfgraph_ingestion import SelfGraphHydraDBProjection
    from chronorag.evidence.contracts import TokenCounter
    from chronorag.generation.contracts import CompletionProvider
    from chronorag.ingestion.pipeline import IngestionPipeline
    from chronorag.retrieval.dense import DenseRetriever
    from chronorag.retrieval.engines import GraphRetriever, LexicalRetriever


class Application:
    def __init__(
        self,
        settings: Settings,
        *,
        extractor: Extractor | None = None,
        extraction_version: str | None = None,
        completion_provider: "CompletionProvider | None" = None,
        token_counter: "TokenCounter | None" = None,
    ) -> None:
        from chronorag.adapters.sqlite_sources import SQLiteSources

        self.settings = settings
        if (extractor is None) != (extraction_version is None):
            from chronorag.errors import ContractError

            raise ContractError("an injected extractor requires its version")
        self._extractor = extractor
        self._extraction_version = extraction_version
        if (completion_provider is None) != (token_counter is None):
            from chronorag.errors import ContractError

            raise ContractError("an injected completion provider requires its token counter")
        self._completion_provider = completion_provider
        self.sources = SQLiteSources(settings.ledger)
        self._projection: SelfGraphHydraDBProjection | None = None
        self._dense: DenseRetriever | None = None
        self._components: tuple[IngestionPipeline, LexicalRetriever, GraphRetriever] | None = None
        self._counter: TokenCounter | None = token_counter
        self._groq: GroqCompletionProvider | None = None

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
            self._extractor if self._extractor is not None else SelfGraphRegexExtractor(),
            self._projection,
            extraction_version=self._extraction_version or EXTRACTION_VERSION,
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
        return await self.ingest_document(document, budget)

    async def ingest_document(
        self, document: SourceDocument, budget: BudgetTracker
    ) -> IngestionReceipt:
        if document.collection != self.settings.collection:
            raise ChronoRAGError(
                ErrorCode.INVALID_INPUT, "source collection differs from application"
            )
        ingestion, _, _ = self._graph_components()
        assert self._projection is not None
        await self._projection.initialize(budget)
        return await ingestion.ingest(document, budget)

    async def remove_source(self, source: str, budget: BudgetTracker) -> StoreWrite:
        ingestion, _, _ = self._graph_components()
        return await ingestion.delete(self.settings.collection, source, budget)

    async def retrieve(
        self,
        query: Query,
        budget: BudgetTracker,
        *,
        depth: int = 2,
        start: str | None = None,
        end: str | None = None,
        step_timeout: float | None = None,
        allow_fallback: bool = True,
    ) -> RetrievalResult:
        from chronorag.adapters.json_traces import JsonTraceStore
        from chronorag.observability.traces import RunState, TraceRecorder
        from chronorag.planning.executor import PlanExecutor
        from chronorag.planning.rules import RulesPlanner

        recorder = TraceRecorder(query)
        store = JsonTraceStore(self.settings.trace_dir)
        await store.write(recorder.trace, initial=True)
        application = self

        class Runner:
            async def retrieve(self, query: Query, budget: BudgetTracker) -> RetrievalResult:
                return await application._retrieve_strategy(
                    query,
                    budget,
                    depth=depth,
                    start=start,
                    end=end,
                )

        try:
            if query.collection != self.settings.collection:
                raise ChronoRAGError(
                    ErrorCode.INVALID_INPUT, "query collection differs from application"
                )
            if (start is None) != (end is None):
                raise ChronoRAGError(ErrorCode.INVALID_INPUT, "provide both path endpoints")
            if start is not None and query.strategy not in {
                Strategy.AUTO,
                Strategy.GRAPH,
                Strategy.TEMPORAL,
            }:
                raise ChronoRAGError(
                    ErrorCode.UNSUPPORTED, "path endpoints require graph retrieval"
                )
            plan = await RulesPlanner(
                allow_fallback=allow_fallback,
                path_requested=start is not None,
                step_timeout=step_timeout,
            ).plan(query, budget)
            report = await PlanExecutor(Runner()).execute(plan, budget, recorder)
            if report.failure is not None:
                raise report.failure
            assert report.result is not None
            return report.result
        except asyncio.CancelledError:
            if recorder.trace.state is RunState.RUNNING:
                recorder.finish(RunState.CANCELLED, budget.usage)
            raise
        except Exception as error:
            if recorder.trace.state is RunState.RUNNING:
                if not recorder.trace.steps:
                    recorder.trace = replace(recorder.trace, reason="planning_failed")
                recorder.finish(
                    RunState.FAILED,
                    budget.usage,
                    (
                        error.code
                        if isinstance(error, ChronoRAGError)
                        else ErrorCode.BACKEND_FAILURE,
                    ),
                )
            raise
        finally:
            primary_error = sys.exception()
            try:
                await store.write(recorder.trace)
            except Exception:
                if primary_error is None:
                    raise

    async def _retrieve_strategy(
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

    async def ask(
        self,
        query: Query,
        budget: BudgetTracker,
        *,
        depth: int = 2,
        start: str | None = None,
        end: str | None = None,
        step_timeout: float | None = None,
        allow_fallback: bool = True,
        policy: GenerationPolicy | None = None,
        functional_predicates: tuple[str, ...] = (),
    ) -> AnswerResult:
        from chronorag.adapters.json_traces import JsonTraceStore
        from chronorag.evidence.contracts import EvidencePolicy
        from chronorag.evidence.processor import EvidenceProcessor
        from chronorag.generation.cited import CitedGenerator
        from chronorag.generation.workflow import AnswerEngine
        from chronorag.observability.answers import AnswerRecorder
        from chronorag.observability.traces import RunState, TraceRecorder
        from chronorag.planning.executor import ExecutionReport, PlanExecutor
        from chronorag.planning.rules import RulesPlanner

        recorder = AnswerRecorder(query)
        store = JsonTraceStore(self.settings.trace_dir)
        await store.write(recorder.trace, initial=True)
        generation_policy = policy or GenerationPolicy()
        application = self

        class Runner:
            async def retrieve(self, query: Query, budget: BudgetTracker) -> RetrievalResult:
                return await application._retrieve_strategy(
                    query, budget, depth=depth, start=start, end=end
                )

        class Retrieval:
            async def execute(self, query: Query, budget: BudgetTracker) -> ExecutionReport:
                plan = await RulesPlanner(
                    allow_fallback=allow_fallback,
                    path_requested=start is not None,
                    step_timeout=step_timeout,
                ).plan(query, budget)
                return await PlanExecutor(Runner()).execute(plan, budget, TraceRecorder(query))

        try:
            recorder.start("configuration")
            if query.collection != self.settings.collection or (start is None) != (end is None):
                raise ChronoRAGError(
                    ErrorCode.INVALID_INPUT, "invalid answer collection or path endpoints"
                )
            if start is not None and query.strategy not in {
                Strategy.AUTO,
                Strategy.GRAPH,
                Strategy.TEMPORAL,
            }:
                raise ChronoRAGError(
                    ErrorCode.UNSUPPORTED, "path endpoints require graph retrieval"
                )
            provider = self._completion_provider
            if provider is None:
                try:
                    from chronorag.adapters.groq_generation import (
                        GPTOSSTokenCounter,
                        GroqCompletionProvider,
                    )
                except ImportError as error:
                    raise ChronoRAGError(
                        ErrorCode.UNSUPPORTED, "install the generation project extra"
                    ) from error
                if not self.settings.groq_api_key.strip():
                    raise ChronoRAGError(
                        ErrorCode.INVALID_INPUT, "set GROQ_API_KEY in the environment"
                    )
                if self._counter is None:
                    task = asyncio.create_task(asyncio.to_thread(GPTOSSTokenCounter))
                    try:
                        async with asyncio.timeout(budget.remaining_seconds):
                            self._counter = await asyncio.shield(task)
                    except (TimeoutError, asyncio.CancelledError) as cancelled:
                        try:
                            await task
                        finally:
                            raise cancelled
                if self._groq is None:
                    self._groq = GroqCompletionProvider(self.settings.groq_api_key, self._counter)
                provider = self._groq
            assert self._counter is not None
            recorder.end(budget)
            processor = EvidenceProcessor(
                self.sources,
                self._counter,
                policy=EvidencePolicy(
                    max_context_tokens=generation_policy.max_context_tokens,
                    functional_predicates=frozenset(functional_predicates),
                ),
            )
            generator = CitedGenerator(
                provider,
                max_output_tokens=generation_policy.max_output_tokens,
                observe=recorder.completion,
            )
            return await AnswerEngine(
                Retrieval(), self.sources, processor, generator, policy=generation_policy
            ).run(query, budget, recorder)
        except asyncio.CancelledError:
            if recorder.trace.execution.state is RunState.RUNNING:
                from chronorag.observability.traces import StepState

                recorder.end(budget, StepState.CANCELLED)
                recorder.finish(RunState.CANCELLED, budget)
            raise
        except Exception as error:
            if recorder.trace.execution.state is RunState.RUNNING:
                from chronorag.observability.traces import StepState

                code = (
                    error.code
                    if isinstance(error, ChronoRAGError)
                    else (
                        ErrorCode.TIMEOUT
                        if isinstance(error, TimeoutError)
                        else ErrorCode.BACKEND_FAILURE
                    )
                )
                recorder.end(
                    budget,
                    StepState.TIMED_OUT if code is ErrorCode.TIMEOUT else StepState.FAILED,
                    error_codes=(code,),
                )
                recorder.finish(
                    RunState.TIMED_OUT if code is ErrorCode.TIMEOUT else RunState.FAILED,
                    budget,
                    codes=(code,),
                )
            if isinstance(error, TimeoutError):
                raise ChronoRAGError(ErrorCode.TIMEOUT, "answer configuration timed out") from error
            if not isinstance(error, ChronoRAGError):
                raise ChronoRAGError(
                    ErrorCode.BACKEND_FAILURE, "answer configuration failed"
                ) from error
            raise
        finally:
            primary_error = sys.exception()
            try:
                await store.write(recorder.trace)
            except Exception:
                if primary_error is None:
                    raise

    async def close(self) -> None:
        try:
            if self._projection is not None:
                await self._projection.close()
        finally:
            if self._groq is not None:
                await self._groq.close()
