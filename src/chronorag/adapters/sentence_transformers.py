"""Pinned CPU embeddings. Runtime reads cached weights and never downloads them."""

import asyncio
import hashlib
import math
from collections import OrderedDict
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

    def __init__(self, cache: Path, *, vector_cache_size: int = 128) -> None:
        if type(vector_cache_size) is not int or not 0 <= vector_cache_size <= 128:
            raise ContractError("embedding vector cache size must be zero through 128")
        self.cache = cache.resolve()
        self._vector_cache_size = vector_cache_size
        self._vectors: OrderedDict[tuple[str, str], tuple[float, ...]] = OrderedDict()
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
        keys = [(self.model_id, hashlib.sha256(text.encode("utf-8")).hexdigest()) for text in texts]
        missing = {
            key: text for key, text in zip(keys, texts, strict=True) if key not in self._vectors
        }
        resolved = dict(self._vectors)
        if missing:
            rows = self._load().encode(
                list(missing.values()),
                batch_size=16,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            vectors = tuple(tuple(float(value) for value in row) for row in rows.tolist())
            if len(vectors) != len(missing) or any(
                len(row) != self.dimensions or any(not math.isfinite(value) for value in row)
                for row in vectors
            ):
                raise ContractError("local model returned invalid vectors")
            resolved.update(zip(missing, vectors, strict=True))
        # embed() owns the model lock and reserves the full input budget even on hits.
        # The worker drains before cancellation releases that lock. No source/index is cached.
        for key in keys:
            if self._vector_cache_size:
                self._vectors[key] = resolved[key]
                self._vectors.move_to_end(key)
                while len(self._vectors) > self._vector_cache_size:
                    self._vectors.popitem(last=False)
        return tuple(resolved[key] for key in keys)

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
