"""Bounded embedding calls with provider-independent validation."""

import asyncio
import math
from collections.abc import Sequence

from chronorag.contracts.budgets import BudgetTracker
from chronorag.contracts.interfaces import Embedder
from chronorag.errors import ChronoRAGError, ContractError, ErrorCode


async def embed_batches(
    embedder: Embedder,
    texts: Sequence[str],
    budget: BudgetTracker,
    *,
    batch_size: int = 16,
) -> tuple[tuple[float, ...], ...]:
    """Providers reserve calls/tokens; this wrapper applies the shared deadline.

    No model is selected implicitly. Embeddings remain an optional ingestion stage.
    """
    if type(batch_size) is not int or not 1 <= batch_size <= 64:
        raise ContractError("embedding batch size must be from 1 to 64")
    if type(embedder.dimensions) is not int or not 1 <= embedder.dimensions <= 4096:
        raise ContractError("invalid embedding dimensions")
    if not embedder.model_id.strip():
        raise ContractError("embedding model identifier is required")
    vectors: list[tuple[float, ...]] = []
    for offset in range(0, len(texts), batch_size):
        batch = texts[offset : offset + batch_size]
        try:
            async with asyncio.timeout(budget.remaining_seconds):
                rows = await embedder.embed(batch, budget)
        except TimeoutError as error:
            raise ChronoRAGError(ErrorCode.TIMEOUT, "embedding deadline exceeded") from error
        if not isinstance(rows, tuple) or len(rows) != len(batch):
            raise ContractError("embedding count does not match the batch")
        for row in rows:
            if not isinstance(row, tuple) or len(row) != embedder.dimensions:
                raise ContractError("embedding dimensions do not match the model")
            if any(type(value) not in (int, float) or not math.isfinite(value) for value in row):
                raise ContractError("embedding values must be finite numbers")
            vectors.append(tuple(float(value) for value in row))
    return tuple(vectors)
