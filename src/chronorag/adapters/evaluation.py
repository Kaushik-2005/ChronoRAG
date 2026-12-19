"""Real application composition for isolated, reproducible evaluation runs."""

import os
import uuid
from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

from chronorag.adapters.json_traces import JsonTraceStore
from chronorag.app import Application
from chronorag.config import Settings
from chronorag.contracts.budgets import BudgetTracker, ExecutionBudget, Usage
from chronorag.contracts.identity import entity_id, source_id
from chronorag.contracts.models import (
    Assertion,
    Chunk,
    Entity,
    ExtractionResult,
    Query,
    RetrievalResult,
    SourceDocument,
    SourceRef,
    WriteState,
)
from chronorag.errors import ChronoRAGError, ContractError, ErrorCode
from chronorag.evaluation.contracts import Condition, Corpus, EvaluationConfig, Fact, PreparedCorpus
from chronorag.evidence.contracts import TokenCounter
from chronorag.generation.contracts import AnswerResult, CompletionProvider
from chronorag.ingestion.preparation import assertion_id
from chronorag.observability.answers import AnswerTrace
from chronorag.observability.traces import ExecutionTrace

EXTRACTION_VERSION = "engineering-annotations:v1"


def fixture_entity(collection: str, name: str) -> str:
    return entity_id(collection, "Component", "benchmark:" + name)


class AnnotatedExtractor:
    """Corpus annotations only. Query text and gold labels never enter this adapter."""

    def __init__(self, collection: str) -> None:
        self.collection = collection
        self.facts: tuple[Fact, ...] = ()

    async def extract(self, chunks: Sequence[Chunk], budget: BudgetTracker) -> ExtractionResult:
        if len(chunks) != 1:
            raise ContractError("annotated benchmark documents must fit one chunk")
        budget.reserve(Usage())
        names = sorted({name for fact in self.facts for name in (fact.subject, fact.object)})
        entities = tuple(
            Entity(
                self.collection,
                fixture_entity(self.collection, name),
                "Component",
                "benchmark:" + name,
                name,
            )
            for name in names
        )
        assertions = tuple(
            Assertion(
                self.collection,
                assertion_id(
                    chunks[0].source,
                    EXTRACTION_VERSION,
                    fixture_entity(self.collection, fact.subject),
                    fact.predicate,
                    fixture_entity(self.collection, fact.object),
                    fact.validity,
                ),
                fixture_entity(self.collection, fact.subject),
                fact.predicate,
                fixture_entity(self.collection, fact.object),
                (chunks[0].source,),
                fact.validity,
                datetime.now(UTC),
                EXTRACTION_VERSION,
            )
            for fact in self.facts
        )
        return ExtractionResult(entities, assertions)


class ApplicationBackend:
    def __init__(
        self, app: Application, prepared: PreparedCorpus, config: EvaluationConfig, annotated: bool
    ) -> None:
        self.app, self.prepared, self.config, self.annotated = app, prepared, config, annotated

    async def execute(
        self,
        query: Query,
        budget: BudgetTracker,
        condition: Condition,
        start: str | None,
        end: str | None,
    ) -> RetrievalResult | AnswerResult:
        if start is not None and end is not None:
            if not self.annotated:
                raise ChronoRAGError(
                    ErrorCode.UNSUPPORTED, "named paths require fixture annotations"
                )
            start, end = (
                fixture_entity(query.collection, start),
                fixture_entity(query.collection, end),
            )
        if self.config.mode == "answer":
            return await self.app.ask(
                query,
                budget,
                depth=condition.depth,
                start=start,
                end=end,
                allow_fallback=condition.fallback,
                policy=replace(self.config.generation, max_corrections=condition.corrections),
                functional_predicates=self.config.functional_predicates,
            )
        return await self.app.retrieve(
            query,
            budget,
            depth=condition.depth,
            start=start,
            end=end,
            allow_fallback=condition.fallback,
        )

    async def resolve(self, source: SourceRef, budget: BudgetTracker) -> Chunk:
        return await self.app.sources.resolve(source, budget)

    async def trace(self, query_id: str) -> ExecutionTrace | AnswerTrace:
        return await JsonTraceStore(self.app.settings.trace_dir).read(query_id)

    async def close(self) -> None:
        await self.app.close()


class ApplicationBackendFactory:
    def __init__(
        self,
        *,
        completion_provider: CompletionProvider | None = None,
        token_counter: TokenCounter | None = None,
    ) -> None:
        if (completion_provider is None) != (token_counter is None):
            raise ContractError("an evaluation provider requires its token counter")
        self.completion_provider = completion_provider
        self.token_counter = token_counter

    async def create(
        self, corpus: Corpus, directory: Path, config: EvaluationConfig
    ) -> ApplicationBackend:
        if os.environ.get("CHRONORAG_EVALUATION_ISOLATED") != "1":
            raise ContractError("set CHRONORAG_EVALUATION_ISOLATED=1 for an isolated test server")
        if config.mode == "answer" and os.environ.get("CHRONORAG_EVALUATION_GROQ_FREE") != "1":
            raise ContractError(
                "answer evaluation requires an explicit Groq Free account assertion"
            )
        directory.mkdir()
        collection = "eval-" + uuid.uuid4().hex
        settings = Settings(
            collection,
            directory / "sources.sqlite3",
            os.getenv("CHRONORAG_HYDRADB_URI"),
            os.getenv("CHRONORAG_HYDRADB_TOKEN", ""),
            model_cache=Path(os.getenv("CHRONORAG_MODEL_CACHE", ".dist/models")).resolve(),
            trace_dir=directory / "traces",
            groq_api_key=os.getenv("GROQ_API_KEY", ""),
        )
        extractor = AnnotatedExtractor(collection) if corpus.annotated else None
        app = Application(
            settings,
            extractor=extractor,
            extraction_version=EXTRACTION_VERSION if extractor else None,
            completion_provider=self.completion_provider,
            token_counter=self.token_counter,
        )
        revisions, checkpoints = [], []
        try:
            for document in corpus.documents:
                budget = BudgetTracker(
                    ExecutionBudget(
                        timeout_seconds=60, max_candidates=5000, max_tokens=100000, max_calls=100
                    )
                )
                if document.deleted:
                    write = await app.remove_source(
                        source_id(collection, "benchmark:" + document.id), budget
                    )
                    if write.state is not WriteState.COMPLETE:
                        raise ChronoRAGError(
                            ErrorCode.PARTIAL_WRITE, "benchmark deletion was incomplete"
                        )
                else:
                    if extractor:
                        extractor.facts = document.facts
                    receipt = await app.ingest_document(
                        SourceDocument(
                            collection,
                            "benchmark:" + document.id,
                            document.revision,
                            document.text.encode(),
                            "text/plain",
                        ),
                        budget,
                    )
                    if not receipt.ready_to_publish:
                        raise ChronoRAGError(
                            ErrorCode.PARTIAL_WRITE, "benchmark ingestion was incomplete"
                        )
                    revisions.append((receipt.revision.revision_id, document.key))
                checkpoints.append((document.key, datetime.now(UTC)))
            return ApplicationBackend(
                app,
                PreparedCorpus(collection, tuple(revisions), tuple(checkpoints)),
                config,
                corpus.annotated,
            )
        except BaseException:
            await app.close()
            raise
