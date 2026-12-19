"""Normalize backend reads against published provenance and explicit time semantics."""

import asyncio
from collections.abc import Callable, Sequence
from dataclasses import replace
from datetime import UTC, datetime

from chronorag.contracts.budgets import BudgetTracker, Usage
from chronorag.contracts.identity import stable_id, validate_id
from chronorag.contracts.models import (
    Assertion,
    Capabilities,
    Diagnostic,
    Evidence,
    Path,
    Query,
    ResultState,
    RetrievalResult,
    Strategy,
)
from chronorag.contracts.temporal import Validity, utc, visible_at
from chronorag.errors import ChronoRAGError, ContractError, ErrorCode
from chronorag.retrieval.contracts import (
    GraphReader,
    GraphRelation,
    PublishedRevision,
    PublishedSources,
    SourceSnapshot,
)


def query_times(query: Query, budget: BudgetTracker, now: datetime) -> tuple[datetime, datetime]:
    if query.budget != budget.limits:
        raise ContractError("query and execution budgets must agree")
    if not query.text.strip() or len(query.text.encode("utf-8")) > 65_536 or query.limit > 100:
        raise ContractError("query text or result limit exceeds the retrieval boundary")
    budget.reserve(Usage())
    known_at = query.temporal.known_at or utc(now)
    return query.temporal.as_of or known_at, known_at


def graph_key(relation: GraphRelation) -> tuple[str, str, str]:
    return relation.subject, relation.predicate, relation.object


def assertion_key(assertion: Assertion) -> tuple[str, str, str]:
    return assertion.subject_id, assertion.predicate, assertion.object_id


def fact_candidates(
    snapshot: SourceSnapshot,
    relation: GraphRelation,
    *,
    as_of: datetime,
    known_at: datetime,
    temporal: bool,
    diagnostics: list[Diagnostic],
) -> list[tuple[Assertion, PublishedRevision]]:
    candidates = []
    bound = False
    for revision in snapshot.revisions:
        for assertion in revision.prepared.extraction.assertions:
            if assertion_key(assertion) != graph_key(relation):
                continue
            bound = True
            recorded_at = max(assertion.recorded_at, revision.published_at)
            visible = visible_at(
                assertion.validity,
                recorded_at,
                assertion.recorded_until,
                as_of=as_of,
                known_at=known_at,
            )
            if visible is False:
                continue
            if temporal and visible is None:
                diagnostics.append(Diagnostic(ErrorCode.UNSUPPORTED, "unknown_validity"))
                continue
            candidates.append((assertion, revision))
    if not bound:
        diagnostics.append(Diagnostic(ErrorCode.NOT_FOUND, "fact_provenance"))
    return sorted(candidates, key=lambda item: item[0].id)


def unknown_dates(
    snapshot: SourceSnapshot,
    *,
    as_of: datetime,
    known_at: datetime,
) -> bool:
    return any(
        visible_at(
            a.validity,
            max(a.recorded_at, r.published_at),
            a.recorded_until,
            as_of=as_of,
            known_at=known_at,
        )
        is None
        for r in snapshot.revisions
        for a in r.prepared.extraction.assertions
    )


def fact_evidence(
    assertion: Assertion,
    revision: PublishedRevision,
    strategy: Strategy,
    *,
    path: Path,
) -> list[Evidence]:
    chunks = {chunk.source: chunk for chunk in revision.prepared.chunks}
    evidence = []
    for source in assertion.sources:
        if source not in chunks:
            raise ChronoRAGError(ErrorCode.NOT_FOUND, "assertion provenance does not resolve")
        evidence.append(
            Evidence(
                stable_id("evidence", source.chunk_id, assertion.id),
                source,
                chunks[source].text,
                strategy,
                1,
                assertion.validity,
                max(assertion.recorded_at, revision.published_at),
                path=path,
                recorded_until=assertion.recorded_until,
            )
        )
    return evidence


async def finish(
    query: Query,
    sources: PublishedSources,
    snapshot: SourceSnapshot,
    evidence: Sequence[Evidence],
    diagnostics: list[Diagnostic],
) -> RetrievalResult:
    if snapshot.uncertain or await sources.snapshot_token(query.collection) != snapshot.token:
        diagnostics.append(Diagnostic(ErrorCode.PARTIAL_WRITE, "publication", True))
    unique: dict[str, Evidence] = {}
    for item in evidence:
        if item.source.collection != query.collection:
            raise ContractError("backend evidence escaped collection scope")
        unique.setdefault(item.id, item)
    ranked = tuple(
        replace(item, rank=rank)
        for rank, item in enumerate(list(unique.values())[: query.limit], start=1)
    )
    issues = tuple(dict.fromkeys(diagnostics))
    state = (
        ResultState.PARTIAL if issues else (ResultState.COMPLETE if ranked else ResultState.EMPTY)
    )
    return RetrievalResult(query.query_id, query.collection, state, ranked, issues)


class LexicalRetriever:
    capabilities = Capabilities(frozenset({Strategy.LEXICAL}), recorded_time=False)

    def __init__(
        self,
        sources: PublishedSources,
        reader: GraphReader,
        *,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.sources, self.reader = sources, reader
        self._clock = clock or (lambda: datetime.now(UTC))

    async def retrieve(self, query: Query, budget: BudgetTracker) -> RetrievalResult:
        if query.collection != self.reader.collection:
            raise ContractError("query collection does not match the graph reader")
        if query.strategy is not Strategy.LEXICAL:
            raise ChronoRAGError(ErrorCode.UNSUPPORTED, "this retriever supports lexical queries")
        if query.temporal.as_of is not None or query.temporal.known_at is not None:
            raise ChronoRAGError(ErrorCode.UNSUPPORTED, "use temporal retrieval for time cutoffs")
        as_of, known_at = query_times(query, budget, self._clock())
        try:
            async with asyncio.timeout(budget.remaining_seconds):
                snapshot = await self.sources.snapshot(query.collection, known_at=known_at)
                hits = await self.reader.search(
                    query.text,
                    limit=query.limit,
                    as_of=as_of,
                    known_at=known_at,
                    budget=budget,
                )
                diagnostics: list[Diagnostic] = []
                evidence: list[Evidence] = []
                for hit in sorted(hits, key=lambda item: (-item.score, item.source_id, item.text)):
                    matches = sorted(
                        (
                            (chunk, revision)
                            for revision in snapshot.revisions
                            if revision.prepared.revision.source_id == hit.source_id
                            for chunk in revision.prepared.chunks
                            # SelfGraph 0.3.0 passage output can omit surrounding
                            # ASCII whitespace. Bind to the same source and the
                            # whole retained chunk; never accept an inner substring.
                            if chunk.text == hit.text or chunk.text.strip(" \t\r\n\f\v") == hit.text
                        ),
                        key=lambda item: item[0].source.chunk_id,
                    )
                    if not matches:
                        diagnostics.append(Diagnostic(ErrorCode.NOT_FOUND, "passage_provenance"))
                    for chunk, revision in matches:
                        evidence.append(
                            Evidence(
                                stable_id("evidence", chunk.source.chunk_id, "passage"),
                                chunk.source,
                                chunk.text,
                                Strategy.LEXICAL,
                                1,
                                Validity(),
                                revision.published_at,
                                score=hit.score,
                            )
                        )
                return await finish(query, self.sources, snapshot, evidence, diagnostics)
        except TimeoutError as error:
            raise ChronoRAGError(ErrorCode.TIMEOUT, "lexical retrieval timed out") from error


class GraphRetriever:
    capabilities = Capabilities(
        frozenset({Strategy.GRAPH, Strategy.TEMPORAL}),
        validity_time=True,
        recorded_time=True,
        paths=True,
    )

    def __init__(
        self,
        sources: PublishedSources,
        reader: GraphReader,
        *,
        depth: int = 2,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if type(depth) is not int or not 1 <= depth <= 4:
            raise ContractError("graph depth must be from 1 to 4")
        self.sources, self.reader, self.depth = sources, reader, depth
        self._clock = clock or (lambda: datetime.now(UTC))

    def _validate(self, query: Query, budget: BudgetTracker) -> tuple[datetime, datetime]:
        if query.collection != self.reader.collection:
            raise ContractError("query collection does not match the graph reader")
        if query.strategy not in self.capabilities.strategies:
            raise ChronoRAGError(
                ErrorCode.UNSUPPORTED, "this retriever supports graph and temporal"
            )
        if self.depth > budget.limits.max_depth:
            raise ContractError("graph depth exceeds the execution budget")
        if query.strategy is Strategy.GRAPH and (
            query.temporal.as_of is not None or query.temporal.known_at is not None
        ):
            raise ChronoRAGError(ErrorCode.UNSUPPORTED, "use temporal retrieval for time cutoffs")
        return query_times(query, budget, self._clock())

    async def retrieve(self, query: Query, budget: BudgetTracker) -> RetrievalResult:
        as_of, known_at = self._validate(query, budget)
        temporal = query.strategy is Strategy.TEMPORAL
        try:
            async with asyncio.timeout(budget.remaining_seconds):
                snapshot = await self.sources.snapshot(
                    query.collection, known_at=known_at, history=temporal
                )
                read = await self.reader.retrieve(
                    query.text,
                    depth=self.depth,
                    limit=query.limit,
                    as_of=as_of,
                    known_at=known_at,
                    budget=budget,
                )
                diagnostics = (
                    [Diagnostic(ErrorCode.BUDGET_EXHAUSTED, "graph_read")]
                    if (read.truncated)
                    else []
                )
                if temporal and unknown_dates(snapshot, as_of=as_of, known_at=known_at):
                    diagnostics.append(Diagnostic(ErrorCode.UNSUPPORTED, "unknown_validity"))
                evidence: list[Evidence] = []
                for relation in read.relations:
                    for assertion, revision in fact_candidates(
                        snapshot,
                        relation,
                        as_of=as_of,
                        known_at=known_at,
                        temporal=temporal,
                        diagnostics=diagnostics,
                    ):
                        evidence.extend(
                            fact_evidence(
                                assertion,
                                revision,
                                query.strategy,
                                path=Path(
                                    (assertion.subject_id, assertion.object_id), (assertion.id,)
                                ),
                            )
                        )
                return await finish(query, self.sources, snapshot, evidence, diagnostics)
        except TimeoutError as error:
            raise ChronoRAGError(ErrorCode.TIMEOUT, "graph retrieval timed out") from error

    async def find_path(
        self,
        query: Query,
        start: str,
        end: str,
        budget: BudgetTracker,
    ) -> RetrievalResult:
        validate_id(start, "entity")
        validate_id(end, "entity")
        as_of, known_at = self._validate(query, budget)
        temporal = query.strategy is Strategy.TEMPORAL
        try:
            async with asyncio.timeout(budget.remaining_seconds):
                snapshot = await self.sources.snapshot(
                    query.collection, known_at=known_at, history=temporal
                )
                entities = {
                    e.id: e for r in snapshot.revisions for e in r.prepared.extraction.entities
                }
                if start not in entities or end not in entities:
                    raise ChronoRAGError(ErrorCode.NOT_FOUND, "path endpoint is not published")
                read = await self.reader.find_path(
                    entities[start],
                    entities[end],
                    depth=self.depth,
                    as_of=as_of,
                    known_at=known_at,
                    budget=budget,
                )
                diagnostics = (
                    [Diagnostic(ErrorCode.BUDGET_EXHAUSTED, "graph_path")]
                    if (read.truncated)
                    else []
                )
                if not read.entity_ids:
                    if temporal and unknown_dates(snapshot, as_of=as_of, known_at=known_at):
                        diagnostics.append(Diagnostic(ErrorCode.UNSUPPORTED, "unknown_validity"))
                    return await finish(query, self.sources, snapshot, (), diagnostics)
                if (
                    read.entity_ids[0] != start
                    or read.entity_ids[-1] != end
                    or len(read.entity_ids) != len(read.relations) + 1
                    or len(read.relations) > self.depth
                    or len(set(read.entity_ids)) != len(read.entity_ids)
                ):
                    raise ContractError("backend returned an invalid or cyclic path")
                chosen = []
                for offset, relation in enumerate(read.relations):
                    if {relation.subject, relation.object} != set(
                        read.entity_ids[offset : offset + 2]
                    ):
                        raise ContractError("backend path endpoints do not agree")
                    matches = fact_candidates(
                        snapshot,
                        relation,
                        as_of=as_of,
                        known_at=known_at,
                        temporal=temporal,
                        diagnostics=diagnostics,
                    )
                    if not matches:
                        diagnostics.append(Diagnostic(ErrorCode.NOT_FOUND, "path_provenance"))
                        return await finish(query, self.sources, snapshot, (), diagnostics)
                    chosen.append(matches[0])
                path = Path(read.entity_ids, tuple(a.id for a, _ in chosen))
                evidence = [
                    item
                    for a, revision in chosen
                    for item in fact_evidence(a, revision, query.strategy, path=path)
                ]
                return await finish(query, self.sources, snapshot, evidence, diagnostics)
        except TimeoutError as error:
            raise ChronoRAGError(ErrorCode.TIMEOUT, "graph path retrieval timed out") from error
