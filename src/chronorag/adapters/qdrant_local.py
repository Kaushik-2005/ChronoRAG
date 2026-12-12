"""Qdrant local cosine search over an isolated, bounded published snapshot."""

import asyncio
import math
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import QdrantClient, models

from chronorag.contracts.budgets import BudgetTracker, Usage
from chronorag.errors import ChronoRAGError, ContractError, ErrorCode
from chronorag.retrieval.contracts import VectorHit, VectorPoint


class QdrantLocalSearch:
    def _search(
        self,
        points: tuple[VectorPoint, ...],
        query: tuple[float, ...],
        limit: int,
    ) -> tuple[VectorHit, ...]:
        identifiers = {
            str(uuid5(NAMESPACE_URL, point.source.chunk_id)): point.source for point in points
        }
        if len(identifiers) != len(points):
            raise ContractError("vector points contain duplicate or conflicting identities")
        client = QdrantClient(location=":memory:")
        try:
            client.create_collection(
                collection_name="passages",
                vectors_config=models.VectorParams(
                    size=len(query),
                    distance=models.Distance.COSINE,
                ),
            )
            client.upsert(
                collection_name="passages",
                points=[
                    models.PointStruct(
                        id=str(uuid5(NAMESPACE_URL, point.source.chunk_id)),
                        vector=list(point.vector),
                    )
                    for point in points
                ],
            )
            # Read the whole bounded result set before stable ties are cut. Otherwise
            # equal-score points at the top-k boundary could depend on insertion order.
            response = client.query_points(
                collection_name="passages",
                query=list(query),
                limit=len(points),
                with_payload=False,
                with_vectors=False,
            )
            hits = [
                VectorHit(identifiers[str(hit.id)], float(hit.score)) for hit in response.points
            ]
        finally:
            client.close()
        return tuple(sorted(hits, key=lambda hit: (-hit.score, hit.source.chunk_id))[:limit])

    async def search(
        self,
        points: tuple[VectorPoint, ...],
        query: tuple[float, ...],
        *,
        limit: int,
        budget: BudgetTracker,
    ) -> tuple[VectorHit, ...]:
        if not 1 <= limit <= 100 or len(points) > 128 or not 1 <= len(query) <= 4096:
            raise ContractError("invalid local vector search limits")
        for vector in (query, *(point.vector for point in points)):
            if (
                len(vector) != len(query)
                or not any(vector)
                or any(
                    type(value) not in (int, float) or not math.isfinite(value) for value in vector
                )
            ):
                raise ContractError("vectors must have equal dimensions and finite nonzero values")
        if not points:
            return ()
        budget.reserve(Usage(calls=3, candidates=len(points)))
        task = asyncio.create_task(asyncio.to_thread(self._search, points, query, limit))
        try:
            async with asyncio.timeout(budget.remaining_seconds):
                return await asyncio.shield(task)
        except asyncio.CancelledError as cancelled:
            try:
                await task
            finally:
                raise cancelled
        except TimeoutError as error:
            try:
                await task  # The bounded local operation owns and closes its own client.
            except asyncio.CancelledError:
                raise
            except Exception:
                pass  # Preserve the deadline failure that initiated cleanup.
            raise ChronoRAGError(ErrorCode.TIMEOUT, "local vector search timed out") from error
        except ChronoRAGError:
            raise
        except Exception as error:
            raise ChronoRAGError(ErrorCode.BACKEND_FAILURE, "local vector search failed") from error
