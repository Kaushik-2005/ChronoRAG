"""SelfGraph 0.3.0 integration, using public SDK interfaces only.

Install with ``uv sync --locked --extra hydradb``. No model, cloud call, or
implicit store is configured. The graph namespace must be exclusive to this ledger.
"""

import asyncio
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from importlib.util import find_spec

from selfgraph import (
    Extraction,
    HydraDBStore,
    ParsedDocument,
    SelfGraph,
    normalize_rel_type,
)
from selfgraph import entity_id as sdk_entity_id
from selfgraph.extraction import NERExtractor, chunk_markdown, chunk_text

from chronorag.contracts.budgets import BudgetTracker, Usage
from chronorag.contracts.identity import entity_id, normalized_text
from chronorag.contracts.models import (
    Assertion,
    Chunk,
    Entity,
    ExtractionResult,
    ExtractionWarning,
    SourceRef,
    SourceRevision,
)
from chronorag.contracts.temporal import Validity
from chronorag.errors import ChronoRAGError, ContractError, ErrorCode
from chronorag.ingestion.preparation import assertion_id, chunk_id
from chronorag.ingestion.records import PreparedRevision

EXTRACTION_VERSION = "selfgraph:0.3.0:regex:exact:v1"


class SelfGraphChunker:
    version = "selfgraph:0.3.0:512:64:estimate:v1"

    def split(self, revision: SourceRevision, text: str, media_type: str) -> tuple[Chunk, ...]:
        if find_spec("tiktoken") is not None:
            raise ChronoRAGError(
                ErrorCode.UNSUPPORTED, "this chunking policy requires the estimate tokenizer"
            )
        splitter = chunk_markdown if media_type == "text/markdown" else chunk_text
        result = splitter(text, max_tokens=512, overlap_tokens=64)
        version = f"{self.version}:{media_type}"
        return tuple(
            Chunk(
                SourceRef(
                    revision.collection,
                    revision.source_id,
                    revision.revision_id,
                    chunk_id(revision.revision_id, version, c.start_offset, c.end_offset, c.text),
                ),
                c.text,
                c.start_offset,
                c.end_offset,
                version,
            )
            for c in result
        )


class SelfGraphRegexExtractor:
    """Use the SDK heuristic; preserve exact names and reject ambiguous SDK slugs.

    This heuristic emits Thing/RELATED_TO, not verified domain relationships.
    No fuzzy alias merge, ontology inference or validity-date inference is performed.
    """

    def __init__(self, *, clock: Callable[[], datetime] | None = None) -> None:
        self._extractor = NERExtractor(engine="regex")
        self._clock = clock or (lambda: datetime.now(UTC))

    async def extract(self, chunks: Sequence[Chunk], budget: BudgetTracker) -> ExtractionResult:
        entities: dict[str, Entity] = {}
        assertions: dict[str, Assertion] = {}
        warnings: list[ExtractionWarning] = []
        recorded_at = self._clock()
        for chunk in chunks:
            budget.reserve(Usage(calls=1))
            async with asyncio.timeout(budget.remaining_seconds):
                facts = await self._extractor.extract(
                    ParsedDocument(text=chunk.text, media_type="text/plain")
                )
            mapping: dict[str, str] = {}
            for item in facts.entities:
                name = normalized_text(item.name)
                key = f"regex-exact:{item.type}:{name}"
                core = Entity(
                    chunk.source.collection,
                    entity_id(chunk.source.collection, item.type, key),
                    item.type,
                    key,
                    name,
                )
                sdk_id = item.id or sdk_entity_id(item.type, item.name)
                if sdk_id in mapping and mapping[sdk_id] != core.id:
                    raise ContractError("extractor produced ambiguous entity names")
                mapping[sdk_id] = core.id
                entities[core.id] = core
            for relation in facts.relations:
                if relation.from_entity not in mapping or relation.to_entity not in mapping:
                    raise ContractError("extractor relation endpoint is missing")
                validity = Validity(relation.event_time)
                subject, target = mapping[relation.from_entity], mapping[relation.to_entity]
                identifier = assertion_id(
                    chunk.source, EXTRACTION_VERSION, subject, relation.type, target, validity
                )
                assertions[identifier] = Assertion(
                    chunk.source.collection,
                    identifier,
                    subject,
                    relation.type,
                    target,
                    (chunk.source,),
                    validity,
                    recorded_at,
                    EXTRACTION_VERSION,
                )
            warnings.append(ExtractionWarning("heuristic_regex", chunk.source))
        return ExtractionResult(
            tuple(entities.values()), tuple(assertions.values()), tuple(warnings)
        )


class SelfGraphHydraDBProjection:
    """Thin, write-only M2 adapter. Use one instance per collection."""

    def __init__(
        self,
        *,
        uri: str,
        token: str,
        collection: str,
        canonical_time_filters: bool = False,
    ) -> None:
        from chronorag.contracts.identity import validate_collection

        validate_collection(collection)
        if not token or not uri.startswith(("bolt://", "bolt+s://", "bolt+ssc://")):
            raise ContractError("an explicit Bolt URI and token are required")
        self.collection = collection
        self.canonical_time_filters = canonical_time_filters
        self.graph = SelfGraph(
            store=HydraDBStore(
                uri,
                auth=("neo4j", token),
                connection_timeout=5,
                connection_acquisition_timeout=5,
                max_transaction_retry_time=0,
            ),
            namespace=f"chronorag-{collection}",
            level="light",
            max_tier="light",
            extraction="regex",
            resolver="exact",
        )

    async def initialize(self, budget: BudgetTracker) -> None:
        budget.reserve(Usage(calls=1))
        try:
            async with asyncio.timeout(budget.remaining_seconds):
                await self.graph.initialize()
        except TimeoutError as error:
            raise ChronoRAGError(ErrorCode.TIMEOUT, "graph initialization timed out") from error
        except Exception as error:
            raise ChronoRAGError(
                ErrorCode.BACKEND_FAILURE, "graph initialization failed"
            ) from error

    async def upsert(self, prepared: PreparedRevision, budget: BudgetTracker) -> None:
        if prepared.revision.collection != self.collection:
            raise ContractError("projection collection does not match the source")
        if find_spec("tiktoken") is not None:
            raise ChronoRAGError(ErrorCode.UNSUPPORTED, "projection tokenizer policy changed")
        if not self.canonical_time_filters and any(
            a.validity.end is not None or a.recorded_until is not None
            for a in prepared.extraction.assertions
        ):
            raise ChronoRAGError(
                ErrorCode.UNSUPPORTED, "this write adapter cannot project closed time intervals"
            )
        if any(
            normalize_rel_type(a.predicate) != a.predicate for a in prepared.extraction.assertions
        ):
            raise ContractError("assertion predicates must use the SDK's canonical relation type")
        # SDK explicit IDs bypass name/alias merging. Keep core IDs as external IDs.
        mapping = {
            e.id: f"{sdk_entity_id(e.type, e.name).split(':', 1)[0]}:{e.id.rsplit(':', 1)[1]}"
            for e in prepared.extraction.entities
        }
        facts = Extraction.model_validate(
            {
                "entities": [
                    {
                        "id": mapping[e.id],
                        "type": e.type,
                        "name": e.name,
                        "external_ids": {"chronorag": e.id},
                    }
                    for e in prepared.extraction.entities
                ],
                "relations": [
                    {
                        "from_entity": mapping[a.subject_id],
                        "type": a.predicate,
                        "to_entity": mapping[a.object_id],
                        "event_time": a.validity.start,
                        "properties": {"chronorag_unknown_validity": a.validity.start is None},
                        "evidence": [
                            {
                                "source_id": prepared.revision.source_id,
                                "quote": next(c.text for c in prepared.chunks if c.source == s),
                            }
                            for s in a.sources
                        ],
                    }
                    for a in prepared.extraction.assertions
                ],
            }
        )
        budget.reserve(Usage(calls=1))
        try:
            async with asyncio.timeout(budget.remaining_seconds):
                result = await self.graph.insert.text(
                    prepared.text,
                    source_id=prepared.revision.source_id,
                    metadata={"chronorag_revision": prepared.revision.revision_id},
                    facts=facts,
                    replace_source=True,
                    chunking="markdown"
                    if prepared.chunks[0].chunking_version.endswith("text/markdown")
                    else "tokens",
                )
            if any(
                w.code in {"extraction_partial_failure", "dropped_reserved_relation"}
                for w in result.warnings
            ):
                raise ChronoRAGError(ErrorCode.PARTIAL_WRITE, "graph rejected part of the facts")
        except TimeoutError as error:
            raise ChronoRAGError(ErrorCode.TIMEOUT, "graph write timed out") from error
        except ChronoRAGError:
            raise
        except Exception as error:
            raise ChronoRAGError(ErrorCode.BACKEND_FAILURE, "graph write failed") from error

    async def remove(
        self, collection: str, source: str, keep: tuple[str, ...], budget: BudgetTracker
    ) -> None:
        if collection != self.collection or source in keep or len(keep) > 100:
            raise ContractError("invalid scoped source removal")
        budget.reserve(Usage(calls=1))
        try:
            async with asyncio.timeout(budget.remaining_seconds):
                await self.graph.insert.sync(dict.fromkeys(keep), remove_missing=True)
        except TimeoutError as error:
            raise ChronoRAGError(ErrorCode.TIMEOUT, "graph removal timed out") from error
        except Exception as error:
            raise ChronoRAGError(ErrorCode.BACKEND_FAILURE, "graph removal failed") from error

    async def close(self) -> None:
        await self.graph.close()
