import asyncio
import threading

import pytest

pytest.importorskip("qdrant_client")

from chronorag.adapters.qdrant_local import QdrantLocalSearch  # noqa: E402
from chronorag.adapters.sentence_transformers import SentenceTransformerEmbedder  # noqa: E402
from chronorag.contracts.budgets import BudgetTracker, ExecutionBudget  # noqa: E402
from chronorag.contracts.identity import revision_id, source_id, stable_id  # noqa: E402
from chronorag.contracts.models import SourceRef  # noqa: E402
from chronorag.errors import BudgetExceeded, ContractError  # noqa: E402
from chronorag.retrieval.contracts import VectorPoint  # noqa: E402


def reference(name):
    sid = source_id("demo", f"fixture:{name}")
    return SourceRef("demo", sid, revision_id(sid, "r1", name.encode()), stable_id("chunk", name))


def test_real_qdrant_local_cosine_and_stable_ties():
    async def run():
        points = (
            VectorPoint(reference("a"), (1.0, 0.0)),
            VectorPoint(reference("b"), (1.0, 0.0)),
            VectorPoint(reference("c"), (0.0, 1.0)),
        )
        index = QdrantLocalSearch()
        results = []
        for ordering in (points, tuple(reversed(points))):
            results.append(
                await index.search(
                    ordering, (1.0, 0.0), limit=2, budget=BudgetTracker(ExecutionBudget())
                )
            )
        assert results[0] == results[1]
        assert [hit.source.chunk_id for hit in results[0]] == sorted(
            p.source.chunk_id for p in points[:2]
        )
        assert all(hit.score == pytest.approx(1.0) for hit in results[0])

    asyncio.run(run())


@pytest.mark.parametrize("vector", [(0.0, 0.0), (float("nan"), 1.0), (1.0,)])
def test_vector_validation_rejects_invalid_input(vector):
    async def run():
        with pytest.raises(ContractError):
            await QdrantLocalSearch().search(
                (VectorPoint(reference("a"), vector),),
                (1.0, 0.0),
                limit=1,
                budget=BudgetTracker(ExecutionBudget()),
            )

    asyncio.run(run())


class Matrix:
    def __init__(self, count):
        self.count = count

    def tolist(self):
        return [[1.0] * 384 for _ in range(self.count)]


class Model:
    def __init__(self):
        self.calls = 0
        self.started = threading.Event()
        self.release = None
        self.drained = threading.Event()

    def tokenizer(self, texts, **options):
        assert options["truncation"] is False
        return {"input_ids": [[1] * (len(text.split()) + 2) for text in texts]}

    def encode(self, texts, **options):
        self.calls += 1
        assert options["normalize_embeddings"] is True
        self.started.set()
        if self.release:
            self.release.wait(2)
        self.drained.set()
        return Matrix(len(texts))


def test_embedding_budget_and_no_silent_truncation(tmp_path):
    async def run():
        embedder = SentenceTransformerEmbedder(tmp_path)
        model = Model()
        embedder._model = model
        tracker = BudgetTracker(ExecutionBudget())
        assert len((await embedder.embed(["two words"], tracker))[0]) == 384
        assert tracker.usage.tokens == 4
        with pytest.raises(ContractError):
            await embedder.embed(["word " * 256], BudgetTracker(ExecutionBudget()))
        assert model.calls == 1
        with pytest.raises(BudgetExceeded):
            await embedder.embed(["two words"], BudgetTracker(ExecutionBudget(max_tokens=1)))
        assert model.calls == 1

    asyncio.run(run())


def test_cancelled_cpu_embedding_drains_before_releasing_model(tmp_path):
    async def run():
        embedder = SentenceTransformerEmbedder(tmp_path)
        model = Model()
        model.release = threading.Event()
        embedder._model = model
        task = asyncio.create_task(embedder.embed(["hello"], BudgetTracker(ExecutionBudget())))
        assert await asyncio.to_thread(model.started.wait, 2)
        task.cancel()
        model.release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert model.drained.is_set()
        assert not embedder._lock.locked()

    asyncio.run(run())
