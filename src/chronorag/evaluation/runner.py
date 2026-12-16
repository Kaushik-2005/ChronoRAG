"""Bounded benchmark orchestration. Gold labels never cross the backend interface."""

import asyncio
import hashlib
import json
import random
import re
import uuid
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic
from typing import Any

from chronorag.contracts.budgets import BudgetTracker
from chronorag.contracts.models import Query
from chronorag.contracts.temporal import TemporalQuery, timestamp, visible_at
from chronorag.errors import ChronoRAGError, ContractError, ErrorCode
from chronorag.evaluation.artifacts import Artifacts, manifest
from chronorag.evaluation.contracts import (
    BackendFactory,
    Case,
    Condition,
    Dataset,
    EvaluationBackend,
    EvaluationConfig,
)
from chronorag.evaluation.metrics import answer_scores, ranking
from chronorag.generation.contracts import AnswerResult
from chronorag.observability.answers import AnswerTrace

METRICS = (
    "recall",
    "mrr",
    "ndcg",
    "em",
    "f1",
    "citation_validity",
    "temporal_accuracy",
    "abstention_accuracy",
)


def _row(
    case: Case, condition: Condition, repeat: int, dataset: Dataset, config: EvaluationConfig
) -> dict[str, Any]:
    eligible = {m: bool(case.relevance) and not dataset.oracle for m in ("recall", "mrr", "ndcg")}
    eligible.update(
        {
            "em": bool(case.answers) and config.mode == "answer",
            "f1": bool(case.answers) and config.mode == "answer",
            "citation_validity": config.mode == "answer",
            "temporal_accuracy": False,
            "abstention_accuracy": case.should_abstain is not None and config.mode == "answer",
        }
    )
    return {
        "schema_version": 1,
        "case": case.id,
        "corpus": case.corpus,
        "split": case.split,
        "cohort": case.cohort,
        "condition": condition.id,
        "repeat": repeat,
        "question_sha256": hashlib.sha256(case.question.encode()).hexdigest(),
        "query_id": uuid.uuid4().hex,
        "status": "not_run",
        "error_code": None,
        "elapsed_seconds": None,
        "metrics": dict.fromkeys(METRICS),
        "metric_eligibility": eligible,
        "evidence": [],
        "usage_reserved": None,
        "provider_tokens_reported": None,
        "cutoffs": None,
        "effective_cutoffs": None,
        "abstained": None,
        "trace_available": False,
    }


async def _execute(
    row: dict[str, Any],
    case: Case,
    condition: Condition,
    backend: EvaluationBackend,
    config: EvaluationConfig,
    dataset: Dataset,
) -> None:
    prepared = backend.prepared
    known = dict(prepared.checkpoints)[case.known_after] if case.known_after else case.known_at
    temporal = TemporalQuery(case.as_of, known)
    effective = TemporalQuery() if condition.temporal_policy == "drop" else temporal
    row["cutoffs"] = {
        "as_of": timestamp(temporal.as_of) if temporal.as_of else None,
        "known_at": timestamp(known) if known else None,
    }
    row["effective_cutoffs"] = {
        "as_of": timestamp(effective.as_of) if effective.as_of else None,
        "known_at": timestamp(effective.known_at) if effective.known_at else None,
    }
    query = Query(
        row["query_id"],
        prepared.collection,
        case.question,
        condition.strategy,
        effective,
        config.budget,
        config.k,
    )
    budget = BudgetTracker(config.budget)
    started = monotonic()
    try:
        async with asyncio.timeout(budget.remaining_seconds):
            result = await backend.execute(query, budget, condition, case.start, case.end)
            revisions = dict(prepared.revisions)
            predictions, valid, temporal_values = [], [], []
            for item in result.evidence:
                chunk = await backend.resolve(item.source, budget)
                matched = chunk.source == item.source and item.text in chunk.text
                if item.source.revision_id not in revisions:
                    raise ContractError("evidence refers outside the frozen benchmark corpus")
                predictions.append(revisions[item.source.revision_id])
                valid.append(matched)
                visibility = None
                if case.as_of is not None:
                    visibility = visible_at(
                        item.validity,
                        item.recorded_at,
                        item.recorded_until,
                        as_of=case.as_of,
                        known_at=known or datetime.now(UTC),
                    )
                    if visibility is not None:
                        temporal_values.append(float(visibility))
                row["evidence"].append(
                    {
                        "id": item.id,
                        "source": asdict(item.source),
                        "document": predictions[-1],
                        "rank": item.rank,
                        "score": item.score,
                        "strategy": item.strategy.value,
                        "path": asdict(item.path) if item.path else None,
                        "source_valid": matched,
                        "valid_from": timestamp(item.validity.start)
                        if item.validity.start
                        else None,
                        "valid_until": timestamp(item.validity.end) if item.validity.end else None,
                        "recorded_at": timestamp(item.recorded_at),
                        "recorded_until": timestamp(item.recorded_until)
                        if item.recorded_until
                        else None,
                        "temporal_visible": visibility,
                    }
                )
            row["elapsed_seconds"] = monotonic() - started
            row["status"] = result.state.value
            row["diagnostics"] = [d.code.value for d in result.diagnostics]
            if not dataset.oracle:
                row["metrics"].update(ranking(predictions, dict(case.relevance), config.k))
            row["metrics"]["temporal_accuracy"] = (
                sum(temporal_values) / len(temporal_values) if temporal_values else None
            )
            row["temporal_unknown"] = (
                sum(e["temporal_visible"] is None for e in row["evidence"]) if case.as_of else None
            )
            row["metrics"]["source_resolution"] = sum(valid) / len(valid) if valid else None
            if isinstance(result, AnswerResult):
                row["abstained"] = result.answer.abstained
                row["metrics"]["abstention_accuracy"] = (
                    float(result.answer.abstained == case.should_abstain)
                    if case.should_abstain is not None
                    else None
                )
                quotes, citations = [], []
                lookup = {e.id: e for e in result.evidence}
                if not result.answer.abstained:
                    for line in result.answer.text.splitlines():
                        match = re.fullmatch(r'(".*") \[([1-9][0-9]*)\]', line)
                        if match is None:
                            raise ContractError("invalid cited answer format")
                        quote, label = json.loads(match[1]), int(match[2])
                        if label > len(result.answer.evidence_ids):
                            raise ContractError(
                                "citation label is outside the answer citation list"
                            )
                        eid = result.answer.evidence_ids[label - 1]
                        citations.append(
                            eid in lookup
                            and quote in lookup[eid].text
                            and valid[list(lookup).index(eid)]
                        )
                        quotes.append(quote)
                    row["metrics"]["citation_validity"] = (
                        sum(citations) / len(citations) if citations else None
                    )
                row["metrics"].update(answer_scores(" ".join(quotes), case.answers))
    except asyncio.CancelledError:
        row["status"] = "cancelled"
        row["metrics"] = dict.fromkeys(METRICS)
        raise
    except Exception as error:
        code = (
            error.code
            if isinstance(error, ChronoRAGError)
            else ErrorCode.TIMEOUT
            if isinstance(error, TimeoutError)
            else ErrorCode.BACKEND_FAILURE
        )
        row["status"] = "unsupported" if code is ErrorCode.UNSUPPORTED else "failed"
        row["error_code"] = code.value
        row["metrics"] = dict.fromkeys(METRICS)
    finally:
        row["elapsed_seconds"] = row["elapsed_seconds"] or monotonic() - started
        row["usage_reserved"] = asdict(budget.usage)
        try:
            async with asyncio.timeout(3):
                trace = await backend.trace(query.query_id)
            row["trace_available"] = True
            if isinstance(trace, AnswerTrace):
                row["provider_tokens_reported"] = {
                    "prompt": trace.prompt_tokens,
                    "completion": trace.completion_tokens,
                    "complete": row["status"] in {"complete", "empty"},
                }
        except (ChronoRAGError, OSError, TimeoutError):
            pass


async def run(
    config: EvaluationConfig, dataset: Dataset, factory: BackendFactory
) -> tuple[Path, dict[str, Any]]:
    cases = [
        case
        for case in dataset.cases
        if case.split == config.split
        and (
            not config.case_ids
            or config.dataset_format != "chronorag"
            or case.id in config.case_ids
        )
    ]
    if not cases or len(cases) * len(config.conditions) * config.repeats > 1000:
        raise ContractError("benchmark requires one through 1000 scheduled trials")
    directory = config.output / ("run-" + uuid.uuid4().hex)
    artifacts = Artifacts(directory, manifest(config, dataset))
    jobs = [
        (case, condition, repeat)
        for case in cases
        for condition in config.conditions
        for repeat in range(config.repeats)
    ]
    random.Random(config.seed).shuffle(jobs)
    rows = [_row(case, condition, repeat, dataset, config) for case, condition, repeat in jobs]
    backends: dict[str, EvaluationBackend] = {}
    failed_preparation: dict[str, str] = {}
    state = "partial"
    completed = 0
    try:
        async with asyncio.timeout(config.max_seconds):
            for index, ((case, condition, _), row) in enumerate(zip(jobs, rows, strict=True)):
                try:
                    if case.corpus not in backends and case.corpus not in failed_preparation:
                        corpus = next(c for c in dataset.corpora if c.id == case.corpus)
                        try:
                            corpus_directory = (
                                directory / hashlib.sha256(corpus.id.encode()).hexdigest()[:24]
                            )
                            backend = await factory.create(corpus, corpus_directory, config)
                            backends[case.corpus] = backend
                            artifacts.metadata["corpora"].append(
                                {
                                    "id": corpus.id,
                                    "collection": backend.prepared.collection,
                                    "revisions": backend.prepared.revisions,
                                    "checkpoints": [
                                        (key, timestamp(value))
                                        for key, value in backend.prepared.checkpoints
                                    ],
                                }
                            )
                        except Exception as error:
                            failed_preparation[case.corpus] = (
                                error.code.value
                                if isinstance(error, ChronoRAGError)
                                else ErrorCode.BACKEND_FAILURE.value
                            )
                    if case.corpus in failed_preparation:
                        row["error_code"] = failed_preparation[case.corpus]
                    else:
                        await _execute(row, case, condition, backends[case.corpus], config, dataset)
                finally:
                    artifacts.append(row)
                    completed = index + 1
        state = (
            "complete"
            if all(r["status"] in {"complete", "empty", "unsupported"} for r in rows)
            else "partial"
        )
    except TimeoutError:
        state = "timed_out"
    except asyncio.CancelledError:
        state = "cancelled"
        raise
    finally:
        for row in rows[completed:]:
            row["error_code"] = "timeout" if state == "timed_out" else None
            artifacts.append(row)
        for backend in backends.values():
            try:
                async with asyncio.timeout(5):
                    await backend.close()
            except Exception:
                state = "partial"
        report = artifacts.finish(state, config.seed)
    return directory, report
