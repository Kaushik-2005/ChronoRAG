"""Sanitized, append-only per-query artifacts and case-level aggregate reports."""

import hashlib
import importlib.metadata
import json
import os
import platform
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from typing import Any

from chronorag.errors import ContractError
from chronorag.evaluation.contracts import Dataset, EvaluationConfig
from chronorag.evaluation.metrics import mean_interval, quantile
from chronorag.generation.contracts import MODEL_ID, PROMPT_VERSION


def write_json(path: Path, data: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def manifest(config: EvaluationConfig, dataset: Dataset) -> dict[str, Any]:
    packages: dict[str, str | None] = {}
    for name in (
        "chronorag",
        "selfgraph",
        "sentence-transformers",
        "qdrant-client",
        "torch",
        "groq",
        "tokenizers",
    ):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    source = hashlib.sha256()
    for path in sorted(Path(__file__).resolve().parents[1].rglob("*.py")):
        source.update(path.relative_to(Path(__file__).resolve().parents[1]).as_posix().encode())
        source.update(path.read_bytes())
    return {
        "schema_version": 1,
        "state": "running",
        "started_at": datetime.now(UTC).isoformat(),
        "config_sha256": config.config_sha256,
        "source_sha256": source.hexdigest(),
        "dependency_files_sha256": {
            name: hashlib.sha256(path.read_bytes()).hexdigest()
            for name in ("pyproject.toml", "uv.lock")
            if (path := Path(__file__).resolve().parents[3] / name).is_file()
        },
        "dataset": {
            "name": dataset.name,
            "version": dataset.version,
            "sha256": dataset.sha256,
            "license": dataset.license,
            "source": dataset.source,
            "oracle": dataset.oracle,
            "label_scope": dataset.label_scope,
        },
        "split": config.split,
        "mode": config.mode,
        "seed": config.seed,
        "repeats": config.repeats,
        "k": config.k,
        "budget": asdict(config.budget),
        "generation": asdict(config.generation),
        "functional_predicates": config.functional_predicates,
        "conditions": [asdict(c) for c in config.conditions],
        "packages": packages,
        "hardware": {
            "os": platform.platform(),
            "architecture": platform.machine(),
            "processor": platform.processor(),
            "logical_cpus": os.cpu_count(),
            "python": platform.python_version(),
        },
        "model": MODEL_ID if config.mode == "answer" else None,
        "prompt_version": PROMPT_VERSION if config.mode == "answer" else None,
        "embedding": (
            "sentence-transformers/all-MiniLM-L6-v2@1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
        ),
        "embedding_vector_cache": {
            "capacity": 128,
            "scope": "embedder instance; model ID and exact text SHA-256",
            "reservations": "full validation and reservations on hits",
        },
        "cache": (
            "local weights only; model loads lazily per corpus; Qdrant index rebuilt per query; "
            "no warmup; shuffled sequential jobs"
        ),
        "cost": "retrieval has no external model API cost; local hardware cost excluded"
        if config.mode == "retrieval"
        else "declared Groq Free account; actual billed cost is not observed",
        "uncertainty": (
            "case-level mean; seeded 1000-resample percentile bootstrap; 95% interval; "
            "repeated trials averaged within case"
        ),
        "latency": (
            "execution, trace persistence and source validation; excludes ingestion, "
            "scoring and report I/O; linear quantiles"
        ),
        "corpora": [],
    }


class Artifacts:
    def __init__(self, directory: Path, metadata: dict[str, Any]) -> None:
        directory.mkdir(parents=True, exist_ok=False)
        self.directory, self.metadata = directory, metadata
        self.rows: list[dict[str, Any]] = []
        self.bytes = 0
        write_json(directory / "manifest.json", metadata)

    def append(self, row: dict[str, Any]) -> None:
        text = json.dumps(row, sort_keys=True, allow_nan=False) + "\n"
        self.bytes += len(text.encode())
        if self.bytes > 67_108_864 or len(text.encode()) > 1_048_576:
            raise ContractError("benchmark artifact size limit exceeded")
        with (self.directory / "queries.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
        self.rows.append(row)

    def finish(self, state: str, seed: int) -> dict[str, Any]:
        report = aggregate(self.rows, seed)
        report["state"] = state
        write_json(self.directory / "report.json", report)
        self.metadata["state"] = state
        self.metadata["rows"] = len(self.rows)
        self.metadata["finished_at"] = datetime.now(UTC).isoformat()
        self.metadata["queries_sha256"] = hashlib.sha256(
            (self.directory / "queries.jsonl").read_bytes()
        ).hexdigest()
        write_json(self.directory / "manifest.json", self.metadata)
        return report


def aggregate(rows: list[dict[str, Any]], seed: int) -> dict[str, Any]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[row["condition"], row["cohort"]].append(row)
    summaries = []
    for (condition, cohort), selected in sorted(groups.items()):
        metrics = {}
        names = sorted({name for row in selected for name in row["metrics"]})
        for name in names:
            cases: dict[str, list[float]] = defaultdict(list)
            penalized: dict[str, list[float]] = defaultdict(list)
            for row in selected:
                value = row["metrics"].get(name)
                if value is not None:
                    cases[row["case"]].append(value)
                    penalized[row["case"]].append(value)
                elif row["status"] in {"failed", "not_run", "cancelled"} and row[
                    "metric_eligibility"
                ].get(name, False):
                    penalized[row["case"]].append(0.0)
            metrics[name] = mean_interval([mean(v) for v in cases.values()], seed)
            metrics[name]["failure_penalized"] = mean_interval(
                [mean(v) for v in penalized.values()], seed
            )
        latency = [r["elapsed_seconds"] for r in selected if r["elapsed_seconds"] is not None]
        summaries.append(
            {
                "condition": condition,
                "cohort": cohort,
                "requested": len(selected),
                "status_counts": dict(Counter(r["status"] for r in selected)),
                "metrics": metrics,
                "latency_seconds": {
                    "n": len(latency),
                    "p50": quantile(latency, 0.5),
                    "p95": quantile(latency, 0.95),
                    "p99": quantile(latency, 0.99),
                },
                "reservations_total": {
                    key: sum((r["usage_reserved"] or {}).get(key, 0) for r in selected)
                    for key in ("calls", "candidates", "tokens", "retries", "nodes")
                }
                if all("usage_reserved" in r for r in selected)
                else None,
                "provider_tokens_reported": {
                    "prompt": sum(
                        (r.get("provider_tokens_reported") or {}).get("prompt", 0) for r in selected
                    ),
                    "completion": sum(
                        (r.get("provider_tokens_reported") or {}).get("completion", 0)
                        for r in selected
                    ),
                    "rows_with_reports": sum(
                        r.get("provider_tokens_reported") is not None for r in selected
                    ),
                },
            }
        )
    return {
        "schema_version": 1,
        "requested": len(rows),
        "status_counts": dict(Counter(r["status"] for r in rows)),
        "groups": summaries,
    }
