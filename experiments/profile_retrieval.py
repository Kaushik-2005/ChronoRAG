"""Bounded synthetic ingestion/dense profiling. Run from the repository root."""

import argparse
import asyncio
import cProfile
import hashlib
import json
import os
import platform
import uuid
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

from chronorag.adapters.evaluation import ApplicationBackendFactory
from chronorag.adapters.qdrant_local import QdrantLocalSearch
from chronorag.adapters.sentence_transformers import SentenceTransformerEmbedder
from chronorag.contracts.budgets import BudgetTracker
from chronorag.contracts.models import Query, Strategy
from chronorag.evaluation.config import load_config
from chronorag.evaluation.datasets import load_dataset
from chronorag.retrieval.dense import DenseRetriever


async def run(directory: Path, cache_size: int = 128) -> None:
    config = load_config(Path("experiments/configs/smoke.toml"))
    config = replace(config, budget=replace(config.budget, timeout_seconds=120))
    dataset = load_dataset(config)
    directory.mkdir(parents=True, exist_ok=False)
    samples = []
    embedder = SentenceTransformerEmbedder(
        Path(os.getenv("CHRONORAG_MODEL_CACHE", ".dist/models")), vector_cache_size=cache_size
    )
    index = QdrantLocalSearch()

    class MeasuredEmbedder:
        model_id = embedder.model_id
        dimensions = embedder.dimensions

        async def embed(self, texts, budget):
            started = perf_counter()
            result = await embedder.embed(texts, budget)
            samples.append(
                {"stage": "embedding", "texts": len(texts), "seconds": perf_counter() - started}
            )
            return result

    class MeasuredIndex:
        async def search(self, points, query, *, limit, budget):
            started = perf_counter()
            result = await index.search(points, query, limit=limit, budget=budget)
            samples.append(
                {
                    "stage": "vector_search",
                    "points": len(points),
                    "seconds": perf_counter() - started,
                }
            )
            return result

    started = perf_counter()
    backend = await ApplicationBackendFactory().create(
        dataset.corpora[0], directory / "corpus", config
    )
    ingestion = perf_counter() - started
    cases = [c for c in dataset.cases if c.split == "dev" and c.cohort == "current"]
    retriever = DenseRetriever(backend.app.sources, MeasuredEmbedder(), MeasuredIndex())
    rows = []
    probes = []
    try:
        async with asyncio.timeout(600):
            for repeat in range(3):
                for case in cases:
                    budget = BudgetTracker(config.budget)
                    query = Query(
                        uuid.uuid4().hex,
                        backend.prepared.collection,
                        case.question,
                        Strategy.DENSE,
                        budget=config.budget,
                        limit=5,
                    )
                    started = perf_counter()
                    result = await retriever.retrieve(query, budget)
                    for evidence in result.evidence:
                        assert (
                            evidence.text in (await backend.resolve(evidence.source, budget)).text
                        )
                    rows.append(
                        {
                            "case": case.id,
                            "repeat": repeat,
                            "seconds": perf_counter() - started,
                            "state": result.state.value,
                            "usage": asdict(budget.usage),
                            "documents": [
                                dict(backend.prepared.revisions)[e.source.revision_id]
                                for e in result.evidence
                            ],
                            "scores": [e.score for e in result.evidence],
                        }
                    )
            if cache_size == 0:
                probe_texts = [f"Synthetic retrieval probe component {i}." for i in range(16)]
                for batch_size, concurrency in ((16, 1), (1, 1), (1, 2)):
                    tracker = BudgetTracker(config.budget)
                    gate = asyncio.Semaphore(concurrency)

                    async def batch(texts, gate=gate, tracker=tracker):
                        async with gate:
                            return await embedder.embed(texts, tracker)

                    started = perf_counter()
                    await asyncio.gather(
                        *(batch(probe_texts[i : i + batch_size]) for i in range(0, 16, batch_size))
                    )
                    probes.append(
                        {
                            "texts": 16,
                            "batch_size": batch_size,
                            "concurrency": concurrency,
                            "seconds": perf_counter() - started,
                            "usage": asdict(tracker.usage),
                        }
                    )
    finally:
        await backend.close()
    output = {
        "schema_version": 1,
        "dataset_sha256": dataset.sha256,
        "model": embedder.model_id,
        "vector_cache_size": cache_size,
        "ingestion_seconds": ingestion,
        "rows": rows,
        "stages": samples,
        "batching_concurrency_probes": probes,
        "python": platform.python_version(),
        "os": platform.platform(),
        "cpus": os.cpu_count(),
        "source_sha256": hashlib.sha256(
            Path("src/chronorag/adapters/sentence_transformers.py").read_bytes()
        ).hexdigest(),
        "limits": asdict(config.budget),
        "notes": (
            "fixed dev order; first model load included; "
            "main-thread cProfile omits native worker internals; no held-out queries"
        ),
    }
    (directory / "measurements.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {"directory": str(directory), "queries": len(rows), "ingestion_seconds": ingestion}
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--vector-cache-size", type=int, choices=(0, 128), default=128)
    arguments = parser.parse_args()
    profiler = cProfile.Profile()
    try:
        profiler.runcall(asyncio.run, run(arguments.output, arguments.vector_cache_size))
    finally:
        if arguments.output.is_dir():
            profiler.dump_stats(str(arguments.output / "main-thread.pstats"))
