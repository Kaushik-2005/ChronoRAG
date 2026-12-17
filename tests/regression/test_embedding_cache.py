"""Caching must preserve validation, reservations, model policy and cancellation."""

import asyncio
import threading

import pytest

from chronorag.adapters.sentence_transformers import SentenceTransformerEmbedder
from chronorag.contracts.budgets import BudgetTracker, ExecutionBudget
from chronorag.errors import BudgetExceeded, ContractError


class Matrix:
    def __init__(self, texts):
        self.texts = texts

    def tolist(self):
        return [[float(len(text))] * 384 for text in self.texts]


class Model:
    def __init__(self):
        self.batches = []
        self.started = threading.Event()
        self.release = None

    def tokenizer(self, texts, **options):
        return {"input_ids": [[1] * (len(t.split()) + 2) for t in texts]}

    def encode(self, texts, **options):
        self.batches.append(tuple(texts))
        self.started.set()
        if self.release:
            self.release.wait(2)
        return Matrix(texts)


def test_cached_and_uncached_vectors_match_with_equal_reservations(tmp_path):
    async def run():
        outputs, usages = [], []
        for size in (0, 2):
            embedder = SentenceTransformerEmbedder(tmp_path, vector_cache_size=size)
            model = Model()
            embedder._model = model
            for _ in range(2):
                budget = BudgetTracker(ExecutionBudget())
                outputs.append(await embedder.embed(["a", "longer", "a"], budget))
                usages.append(budget.usage)
            assert len(model.batches) == (2 if size == 0 else 1)
            assert len(embedder._vectors) <= size
        assert all(value == outputs[0] for value in outputs)
        assert all(value == usages[0] for value in usages)

    asyncio.run(run())


def test_eviction_content_changes_and_model_identity_invalidate(tmp_path):
    async def run():
        embedder = SentenceTransformerEmbedder(tmp_path, vector_cache_size=1)
        model = Model()
        embedder._model = model
        for text in ("a", "b", "a"):
            await embedder.embed([text], BudgetTracker(ExecutionBudget()))
        assert len(model.batches) == 3
        embedder.model_id = "different-policy"
        await embedder.embed(["a"], BudgetTracker(ExecutionBudget()))
        assert len(model.batches) == 4
        assert len(embedder._vectors) == 1
        with pytest.raises(BudgetExceeded):
            await embedder.embed(["a"], BudgetTracker(ExecutionBudget(max_tokens=1)))
        with pytest.raises(ContractError):
            await embedder.embed(["word " * 256], BudgetTracker(ExecutionBudget()))
        assert len(model.batches) == 4

    asyncio.run(run())


def test_cancelled_fill_drains_and_retains_only_complete_vectors(tmp_path):
    async def run():
        embedder = SentenceTransformerEmbedder(tmp_path)
        model = Model()
        model.release = threading.Event()
        embedder._model = model
        task = asyncio.create_task(embedder.embed(["a"], BudgetTracker(ExecutionBudget())))
        assert await asyncio.to_thread(model.started.wait, 2)
        task.cancel()
        model.release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not embedder._lock.locked()
        await embedder.embed(["a"], BudgetTracker(ExecutionBudget()))
        assert len(model.batches) == 1

    asyncio.run(run())


@pytest.mark.parametrize("size", [-1, 129, True])
def test_invalid_cache_sizes(size, tmp_path):
    with pytest.raises(ContractError):
        SentenceTransformerEmbedder(tmp_path, vector_cache_size=size)
