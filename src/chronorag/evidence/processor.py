"""Canonical provenance checks and bounded, whole-path context selection."""

import asyncio
from dataclasses import dataclass, replace
from datetime import UTC, datetime

from chronorag.contracts.budgets import BudgetTracker, Usage, count
from chronorag.contracts.identity import stable_id
from chronorag.contracts.interfaces import Reranker
from chronorag.contracts.models import (
    Assertion,
    Chunk,
    Evidence,
    Query,
    ResultState,
    RetrievalResult,
    SourceRef,
    Strategy,
)
from chronorag.contracts.temporal import Validity, utc, visible_at
from chronorag.errors import BudgetExceeded, ChronoRAGError, ContractError, ErrorCode
from chronorag.evidence.contracts import (
    EvidenceContext,
    EvidenceIssue,
    EvidencePolicy,
    EvidenceSources,
    TokenCounter,
    render_context,
)
from chronorag.evidence.fusion import fuse
from chronorag.retrieval.contracts import PublishedRevision, SourceSnapshot
from chronorag.retrieval.engines import fact_evidence


@dataclass(frozen=True, slots=True)
class _Index:
    chunks: dict[SourceRef, tuple[Chunk, PublishedRevision]]
    assertions: dict[str, tuple[Assertion, PublishedRevision]]


def _index(snapshot: SourceSnapshot) -> _Index:
    if (
        len(snapshot.revisions) > 100
        or sum(len(r.prepared.chunks) for r in snapshot.revisions) > 5000
        or sum(len(r.prepared.extraction.assertions) for r in snapshot.revisions) > 5000
    ):
        raise BudgetExceeded("evidence_snapshot")
    chunks = {
        chunk.source: (chunk, revision)
        for revision in snapshot.revisions
        for chunk in revision.prepared.chunks
    }
    facts = [
        (assertion, revision)
        for revision in snapshot.revisions
        for assertion in revision.prepared.extraction.assertions
    ]
    assertions = {assertion.id: (assertion, revision) for assertion, revision in facts}
    if len(assertions) != len(facts):
        raise ContractError("snapshot has duplicate assertion identities")
    return _Index(chunks, assertions)


def _membership(
    assertion: Assertion, revision: PublishedRevision, as_of: datetime, known_at: datetime
) -> bool | None:
    return visible_at(
        assertion.validity,
        max(assertion.recorded_at, revision.published_at),
        assertion.recorded_until,
        as_of=as_of,
        known_at=known_at,
    )


def _verify(
    item: Evidence,
    index: _Index,
    *,
    as_of: datetime,
    known_at: datetime,
    temporal: bool,
) -> tuple[EvidenceIssue | None, str | None, bool]:
    binding = index.chunks.get(item.source)
    if binding is None or binding[0].text != item.text:
        return EvidenceIssue.PROVENANCE, None, False
    _, revision = binding
    if item.path is None:
        expected = stable_id("evidence", item.source.chunk_id, "passage")
        if (
            item.strategy not in {Strategy.LEXICAL, Strategy.DENSE, Strategy.HYBRID}
            or item.id != expected
            or item.validity != Validity()
            or item.recorded_at != revision.published_at
            or item.recorded_until is not None
        ):
            return EvidenceIssue.PROVENANCE, None, False
        return (EvidenceIssue.TEMPORAL if temporal else None), None, True
    if item.strategy not in {Strategy.GRAPH, Strategy.TEMPORAL}:
        return EvidenceIssue.PROVENANCE, None, False
    path = item.path
    own = None
    unknown = False
    for position, identifier in enumerate(path.assertion_ids):
        fact = index.assertions.get(identifier)
        if fact is None:
            return EvidenceIssue.PROVENANCE, None, False
        assertion, publication = fact
        if {assertion.subject_id, assertion.object_id} != set(
            path.entity_ids[position : position + 2]
        ):
            return EvidenceIssue.PROVENANCE, None, False
        visible = _membership(assertion, publication, as_of, known_at)
        if visible is False or (temporal and visible is None):
            return EvidenceIssue.TEMPORAL, None, False
        unknown |= visible is None
        if item.id == stable_id("evidence", item.source.chunk_id, identifier):
            canonical = fact_evidence(assertion, publication, item.strategy, path=path)
            if not any(
                replace(row, rank=1, score=None) == replace(item, rank=1, score=None)
                for row in canonical
            ):
                return EvidenceIssue.PROVENANCE, None, False
            own = identifier
    if own is None:
        return EvidenceIssue.PROVENANCE, None, False
    return None, own, unknown


class EvidenceProcessor:
    def __init__(
        self,
        sources: EvidenceSources,
        counter: TokenCounter,
        *,
        policy: EvidencePolicy | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        self.sources, self.counter, self.policy, self.reranker = (
            sources,
            counter,
            policy or EvidencePolicy(),
            reranker,
        )

    async def _tokens(self, items: tuple[Evidence, ...]) -> int:
        task = asyncio.create_task(
            asyncio.to_thread(lambda: self.counter.count(render_context(items)))
        )
        try:
            value = await asyncio.shield(task)
        except asyncio.CancelledError as cancelled:
            try:
                await task
            finally:
                raise cancelled
        except ChronoRAGError:
            raise
        except Exception as error:
            raise ChronoRAGError(
                ErrorCode.BACKEND_FAILURE, "context token counting failed"
            ) from error
        count(value, "context_tokens")
        return value

    @staticmethod
    def _ordered(items: list[Evidence], order: list[Evidence]) -> tuple[Evidence, ...]:
        identifiers = {item.id for item in items}
        return tuple(
            replace(item, rank=rank)
            for rank, item in enumerate((item for item in order if item.id in identifiers), 1)
        )

    async def process(
        self,
        query: Query,
        results: tuple[RetrievalResult, ...],
        budget: BudgetTracker,
        *,
        reference_time: datetime | None = None,
    ) -> EvidenceContext:
        if query.budget != budget.limits:
            raise ContractError("query and processing budget differ")
        budget.reserve(Usage())
        now = utc(reference_time) if reference_time is not None else datetime.now(UTC)
        known_at = query.temporal.known_at or now
        as_of = query.temporal.as_of or known_at
        temporal = (
            query.strategy is Strategy.TEMPORAL
            or query.temporal.as_of is not None
            or query.temporal.known_at is not None
        )
        hits = fuse(query, results)
        issues = (
            [EvidenceIssue.PARTIAL_RETRIEVAL]
            if any(result.state is ResultState.PARTIAL for result in results)
            else []
        )
        try:
            async with asyncio.timeout(budget.remaining_seconds):
                snapshot = await self.sources.snapshot(
                    query.collection, known_at=known_at, history=temporal
                )
                index = _index(snapshot)
                verified: list[Evidence] = []
                owners: dict[str, str | None] = {}
                unknown: dict[str, bool] = {}
                for hit in hits:
                    item = hit.evidence
                    if item.path is not None and (
                        len(item.path.assertion_ids) > budget.limits.max_depth
                        or len(set(item.path.entity_ids)) > budget.limits.max_nodes
                    ):
                        raise ContractError("evidence path exceeds the query limits")
                    issue, owner, undated = _verify(
                        item, index, as_of=as_of, known_at=known_at, temporal=temporal
                    )
                    if issue is None:
                        try:
                            resolved = await self.sources.resolve(item.source, budget)
                        except ChronoRAGError as error:
                            if error.code is not ErrorCode.NOT_FOUND:
                                raise
                            issue = EvidenceIssue.PROVENANCE
                        else:
                            if resolved.source != item.source or resolved.text != item.text:
                                issue = EvidenceIssue.PROVENANCE
                    if issue is not None:
                        issues.append(issue)
                        continue
                    verified.append(item)
                    owners[item.id], unknown[item.id] = owner, undated
                if self.reranker is not None and verified:
                    original = {item.id: item for item in verified}
                    ranked = await self.reranker.rank(query, tuple(verified), budget)
                    if (
                        not isinstance(ranked, tuple)
                        or len(ranked) != len(original)
                        or {item.id for item in ranked} != set(original)
                        or any(
                            replace(item, rank=1, score=None)
                            != replace(original[item.id], rank=1, score=None)
                            for item in ranked
                        )
                    ):
                        raise ContractError("reranker must preserve verified evidence")
                    verified = list(ranked)
                groups: dict[tuple[str, ...], list[Evidence]] = {}
                for item in verified:
                    key = (
                        ("path", *item.path.entity_ids, *item.path.assertion_ids)
                        if item.path
                        else ("item", item.id)
                    )
                    groups.setdefault(key, []).append(item)
                complete_groups = []
                for rows in groups.values():
                    path = rows[0].path
                    if path and {owners[row.id] for row in rows} != set(path.assertion_ids):
                        issues.append(EvidenceIssue.INCOMPLETE_PATH)
                        continue
                    complete_groups.append(rows)
                conflict_ids = self._conflicts(verified, index, as_of, known_at)
                if conflict_ids:
                    issues.append(EvidenceIssue.CONFLICT)
                token_limit = min(
                    self.policy.max_context_tokens, budget.limits.max_tokens - budget.usage.tokens
                )
                if await self._tokens(()) > token_limit:
                    raise BudgetExceeded("context_tokens")
                selected: list[Evidence] = []
                represented: set[str] = set()
                # First offer one group from each source, then remaining ranked groups.
                priority, rest = [], []
                for rows in complete_groups:
                    ids = {row.source.source_id for row in rows}
                    if ids <= represented:
                        rest.append(rows)
                    else:
                        priority.append(rows)
                        represented.update(ids)
                for rows in (*priority, *rest):
                    candidate = self._ordered([*selected, *rows], verified)
                    if (
                        len(candidate) > self.policy.max_items
                        or await self._tokens(candidate) > token_limit
                    ):
                        issues.append(EvidenceIssue.CONTEXT_LIMIT)
                    else:
                        selected.extend(rows)
                final = self._ordered(selected, verified)
                if not final:
                    issues.append(EvidenceIssue.EMPTY)
                if (
                    snapshot.uncertain
                    or await self.sources.snapshot_token(query.collection) != snapshot.token
                ):
                    issues.append(EvidenceIssue.PUBLICATION)
                budget.reserve(Usage())
                return EvidenceContext(
                    query.query_id,
                    query.collection,
                    final,
                    tuple(dict.fromkeys(issues)),
                    any(unknown[item.id] for item in final),
                    conflict_ids,
                    await self._tokens(final),
                    snapshot.token,
                    as_of,
                    known_at,
                )
        except TimeoutError as error:
            raise ChronoRAGError(ErrorCode.TIMEOUT, "evidence processing timed out") from error

    def _conflicts(
        self,
        evidence: list[Evidence],
        index: _Index,
        as_of: datetime,
        known_at: datetime,
    ) -> tuple[str, ...]:
        selected_sources = {item.source for item in evidence}
        relevant = {
            (a.subject_id, a.predicate)
            for a, _ in index.assertions.values()
            if selected_sources.intersection(a.sources)
            and a.predicate in self.policy.functional_predicates
        }
        groups: dict[tuple[str, str], list[Assertion]] = {}
        for assertion, revision in index.assertions.values():
            key = assertion.subject_id, assertion.predicate
            if key in relevant and _membership(assertion, revision, as_of, known_at) is not False:
                groups.setdefault(key, []).append(assertion)
        return tuple(
            sorted(
                {
                    a.id
                    for rows in groups.values()
                    if len({a.object_id for a in rows}) > 1
                    for a in rows
                }
            )
        )
