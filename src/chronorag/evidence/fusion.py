"""Equal-weight reciprocal rank fusion. Scores from different backends are not compared."""

from dataclasses import replace

from chronorag.contracts.models import Evidence, Query, RetrievalResult
from chronorag.errors import BudgetExceeded, ChronoRAGError, ContractError, ErrorCode
from chronorag.evidence.contracts import FusedEvidence


def fuse(query: Query, results: tuple[RetrievalResult, ...]) -> tuple[FusedEvidence, ...]:
    if not isinstance(results, tuple) or not 1 <= len(results) <= 32:
        raise ContractError("fusion requires one through 32 result lists")
    if sum(len(result.evidence) for result in results) > min(300, query.budget.max_candidates):
        raise BudgetExceeded("evidence_candidates")
    if any(
        result.query_id != query.query_id or result.collection != query.collection
        for result in results
    ):
        raise ContractError("retrieval results differ from the query scope")
    scores: dict[str, float] = {}
    items: dict[str, Evidence] = {}
    size = 0
    for result in results:
        if {item.rank for item in result.evidence} != set(range(1, len(result.evidence) + 1)):
            raise ContractError("each fusion list must contain unique contiguous ranks")
        for item in result.evidence:
            if len(item.text) > 1_048_576:
                raise BudgetExceeded("evidence_bytes")
            size += len(item.text.encode("utf-8"))
            if size > 1_048_576:
                raise BudgetExceeded("evidence_bytes")
            prior = items.get(item.id)
            if prior is not None and replace(
                prior, rank=1, score=None, strategy=item.strategy
            ) != replace(
                item,
                rank=1,
                score=None,
            ):
                raise ChronoRAGError(
                    ErrorCode.CONFLICT, "evidence identity has inconsistent content or metadata"
                )
            items.setdefault(item.id, item)
            scores[item.id] = scores.get(item.id, 0.0) + 1 / (60 + item.rank)
    return tuple(
        FusedEvidence(replace(items[key], rank=rank), scores[key])
        for rank, key in enumerate(sorted(items, key=lambda key: (-scores[key], key)), 1)
    )
