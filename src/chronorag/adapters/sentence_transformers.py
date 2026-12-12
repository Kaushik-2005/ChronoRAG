"""Pinned CPU embeddings. Runtime reads cached weights and never downloads them."""

import asyncio
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from chronorag.contracts.budgets import BudgetTracker, Usage
from chronorag.contracts.identity import required_text
from chronorag.errors import ChronoRAGError, ContractError, ErrorCode

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


class SentenceTransformerEmbedder:
    model_id = f"{MODEL_NAME}@{MODEL_REVISION}:cpu:normalized:256:v1"
    dimensions = 384

    def __init__(self, cache: Path) -> None:
        self.cache = cache.resolve()
        self._model: SentenceTransformer | None = None
        self._lock = asyncio.Lock()

    def _load(self) -> "SentenceTransformer":
        if self._model is None:
            if not self.cache.is_dir():
                raise ChronoRAGError(
                    ErrorCode.NOT_FOUND, "pinned embedding model cache does not exist"
                )
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as error:
                raise ChronoRAGError(
                    ErrorCode.UNSUPPORTED, "install the dense project extra"
                ) from error

            try:
                model = SentenceTransformer(
                    MODEL_NAME,
                    revision=MODEL_REVISION,
                    cache_folder=str(self.cache),
                    device="cpu",
                    local_files_only=True,
                    trust_remote_code=False,
                    token=False,
                    model_kwargs={"use_safetensors": True},
                )
            except OSError as error:
                raise ChronoRAGError(
                    ErrorCode.NOT_FOUND, "pinned embedding model is not cached; download it first"
                ) from error
            if model.get_embedding_dimension() != self.dimensions or model.max_seq_length != 256:
                raise ContractError("cached model dimensions or input policy differ from the pin")
            self._model = model
        return self._model

    async def _worker[T](self, operation: Callable[[], T]) -> T:
        task = asyncio.create_task(asyncio.to_thread(operation))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError as cancelled:
            # CPU work cannot be stopped safely in a thread. Drain the bounded batch
            # before releasing the model lock, then propagate cancellation.
            try:
                await task
            finally:
                raise cancelled
        except ChronoRAGError:
            raise
        except Exception as error:
            raise ChronoRAGError(ErrorCode.BACKEND_FAILURE, "local embedding failed") from error

    def _lengths(self, texts: tuple[str, ...]) -> tuple[int, ...]:
        tokenizer = self._load().tokenizer
        encoded = tokenizer(
            list(texts),
            truncation=False,
            padding=False,
            add_special_tokens=True,
            return_attention_mask=False,
            return_token_type_ids=False,
        )
        return tuple(len(row) for row in encoded["input_ids"])

    def _encode(self, texts: tuple[str, ...]) -> tuple[tuple[float, ...], ...]:
        rows = self._load().encode(
            list(texts),
            batch_size=16,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return tuple(tuple(float(value) for value in row) for row in rows.tolist())

    async def embed(
        self,
        texts: Sequence[str],
        budget: BudgetTracker,
    ) -> tuple[tuple[float, ...], ...]:
        batch = tuple(texts)
        if not batch:
            return ()
        if len(batch) > 16:
            raise ContractError("embedding batches cannot exceed 16 texts")
        for text in batch:
            required_text(text, "embedding text")
            if not text.strip() or len(text.encode("utf-8")) > 65_536:
                raise ContractError("embedding text is empty or exceeds the byte limit")
        try:
            async with asyncio.timeout(budget.remaining_seconds), self._lock:
                lengths = await self._worker(lambda: self._lengths(batch))
                if any(length > 256 for length in lengths):
                    raise ContractError(
                        "embedding input exceeds 256 model tokens; text was not truncated"
                    )
                budget.reserve(Usage(calls=1, tokens=sum(lengths)))
                return await self._worker(lambda: self._encode(batch))
        except TimeoutError as error:
            raise ChronoRAGError(ErrorCode.TIMEOUT, "local embedding timed out") from error
