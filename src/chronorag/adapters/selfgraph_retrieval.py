"""Read SelfGraph 0.3.0 through public search, retrieve and path interfaces."""

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from datetime import datetime

from selfgraph import NotFoundError as SDKNotFoundError
from selfgraph import SelfGraph
from selfgraph import ValidationError as SDKValidationError
from selfgraph import entity_id as sdk_entity_id
from selfgraph.models import Entity as SDKEntity
from selfgraph.models import Relation as SDKRelation

from chronorag.contracts.budgets import BudgetTracker, Usage
from chronorag.contracts.identity import validate_id
from chronorag.contracts.models import Entity
from chronorag.errors import ChronoRAGError, ContractError, ErrorCode
from chronorag.retrieval.contracts import GraphRead, GraphRelation, PassageHit, PathRead


def backend_entity_id(entity: Entity) -> str:
    prefix = sdk_entity_id(entity.type, entity.name).split(":", 1)[0]
    return f"{prefix}:{entity.id.rsplit(':', 1)[1]}"


def core_entity_id(entity: SDKEntity) -> str:
    identifier = entity.external_ids.get("chronorag")
    if identifier is None:
        raise ChronoRAGError(ErrorCode.NOT_FOUND, "graph entity has no retained core identity")
    validate_id(identifier, "entity")
    return identifier


async def sdk_read[T](operation: Callable[[], Awaitable[T]], budget: BudgetTracker) -> T:
    try:
        async with asyncio.timeout(budget.remaining_seconds):
            return await operation()
    except TimeoutError as error:
        raise ChronoRAGError(ErrorCode.TIMEOUT, "graph read timed out") from error
    except SDKNotFoundError as error:
        raise ChronoRAGError(ErrorCode.NOT_FOUND, "graph record does not exist") from error
    except SDKValidationError as error:
        raise ChronoRAGError(ErrorCode.INVALID_INPUT, "graph rejected retrieval options") from error
    except ChronoRAGError:
        raise
    except Exception as error:
        raise ChronoRAGError(ErrorCode.BACKEND_FAILURE, "graph read failed") from error


def normalize_relations(
    relations: Sequence[SDKRelation],
    entities: Sequence[SDKEntity],
) -> tuple[GraphRelation, ...]:
    mapping = {entity.id: core_entity_id(entity) for entity in entities}
    rows = []
    for relation in relations:
        if relation.from_entity not in mapping or relation.to_entity not in mapping:
            raise ChronoRAGError(ErrorCode.NOT_FOUND, "graph relation endpoint is missing")
        rows.append(
            GraphRelation(
                relation.id,
                mapping[relation.from_entity],
                relation.type,
                mapping[relation.to_entity],
            )
        )
    return tuple(rows)


class SelfGraphReader:
    def __init__(self, graph: SelfGraph, *, collection: str) -> None:
        if graph.namespace != f"chronorag-{collection}":
            raise ContractError("graph namespace does not match the collection")
        self.graph, self.collection = graph, collection

    async def search(
        self,
        text: str,
        *,
        limit: int,
        as_of: datetime,
        known_at: datetime,
        budget: BudgetTracker,
    ) -> tuple[PassageHit, ...]:
        budget.reserve(Usage(calls=1, candidates=limit))
        result = await sdk_read(
            lambda: self.graph.search(
                text,
                kinds=["passage"],
                k=limit,
                seeds="bm25",
                rerank="off",
                as_of=as_of,
                known_at=known_at,
            ),
            budget,
        )
        if len(result.hits) > limit:
            raise ContractError("graph search exceeded the candidate limit")
        hits = []
        for hit in result.hits:
            if hit.kind != "passage" or hit.passage is None:
                raise ContractError("passage search returned another hit kind")
            hits.append(PassageHit(hit.passage.source_id, hit.passage.text, hit.score))
        return tuple(hits)

    async def retrieve(
        self,
        text: str,
        *,
        depth: int,
        limit: int,
        as_of: datetime,
        known_at: datetime,
        budget: BudgetTracker,
    ) -> GraphRead:
        candidates = budget.limits.max_candidates - budget.usage.candidates
        tokens = budget.limits.max_tokens - budget.usage.tokens
        if candidates < 1 or tokens < 1:
            from chronorag.errors import BudgetExceeded

            raise BudgetExceeded("graph_read")
        budget.reserve(Usage(calls=1, candidates=candidates, tokens=tokens))
        result = await sdk_read(
            lambda: self.graph.retrieve(
                text,
                strategy="bfs",
                depth=depth,
                k=min(limit, budget.limits.max_nodes),
                max_nodes=budget.limits.max_nodes,
                budget_tokens=tokens,
                as_of=as_of,
                known_at=known_at,
                seeds="bm25",
                rerank="off",
            ),
            budget,
        )
        order = {
            record.id: index
            for index, record in enumerate(result.context_records)
            if record.kind == "relation"
        }
        budget.reserve(Usage(nodes=len(result.subgraph.entities)))
        relations = sorted(result.subgraph.relations, key=lambda r: (order.get(r.id, 10**9), r.id))
        rows = normalize_relations(relations[:candidates], result.subgraph.entities)
        return GraphRead(rows, result.truncated or len(relations) > candidates)

    async def find_path(
        self,
        start: Entity,
        end: Entity,
        *,
        depth: int,
        as_of: datetime,
        known_at: datetime,
        budget: BudgetTracker,
    ) -> PathRead:
        if start.collection != self.collection or end.collection != self.collection:
            raise ContractError("path endpoints escape the collection")
        budget.reserve(Usage(calls=1, candidates=depth))
        result = await sdk_read(
            lambda: self.graph.find_path(
                backend_entity_id(start),
                backend_entity_id(end),
                max_depth=depth,
                direction="both",
                as_of=as_of,
                known_at=known_at,
            ),
            budget,
        )
        if not result.found:
            return PathRead((), (), result.truncated)
        entities = [result.start, *(step.entity for step in result.steps)]
        if len(result.steps) > depth or len(entities) > budget.limits.max_nodes:
            raise ContractError("backend path exceeded the result bounds")
        budget.reserve(Usage(nodes=len({entity.id for entity in entities})))
        rows = normalize_relations([step.relation for step in result.steps], entities)
        return PathRead(tuple(core_entity_id(e) for e in entities), rows, result.truncated)
