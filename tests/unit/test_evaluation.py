"""Known metric values, gold separation, bounded inputs and failed-run accounting."""

import asyncio
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from chronorag.contracts.models import ResultState, RetrievalResult, Strategy
from chronorag.errors import ChronoRAGError, ContractError, ErrorCode
from chronorag.evaluation.artifacts import aggregate
from chronorag.evaluation.config import load_config
from chronorag.evaluation.contracts import Case, Condition, PreparedCorpus
from chronorag.evaluation.datasets import load_dataset
from chronorag.evaluation.metrics import answer_scores, mean_interval, quantile, ranking
from chronorag.evaluation.runner import run

ROOT = Path(__file__).resolve().parents[2]


def configuration(tmp_path):
    return replace(load_config(ROOT / "experiments/configs/smoke.toml"), output=tmp_path)


def test_rank_metrics_collapse_duplicate_chunks_and_grade_gains():
    result = ranking(["wrong", "a", "a", "b"], {"a": 3, "b": 1}, 3)
    assert result["recall"] == 1
    assert result["mrr"] == 0.5
    assert result["ndcg"] == pytest.approx(
        (7 / 1.584962500721156 + 0.5) / (7 + 1 / 1.584962500721156)
    )
    assert ranking([], {"a": 1}, 5) == {"recall": 0, "mrr": 0, "ndcg": 0}
    assert ranking([], {}, 5) == {"recall": None, "mrr": None, "ndcg": None}


def test_answer_normalization_and_no_substring_em():
    assert answer_scores("The REDIS!", ("Redis",)) == {"em": 1, "f1": 1}
    assert answer_scores("Gateway uses Redis", ("Redis",)) == {"em": 0, "f1": 0.5}
    assert answer_scores("no", ("no answer",))["f1"] == 0
    assert answer_scores("anything", ()) == {"em": None, "f1": None}


def test_uncertainty_and_quantiles_are_deterministic():
    assert quantile([1, 2, 3, 4], 0.95) == pytest.approx(3.85)
    assert mean_interval([1], 42)["ci95"] is None
    assert mean_interval([0, 0.5, 1], 42) == mean_interval([0, 0.5, 1], 42)


def test_frozen_fixture_split_and_hash(tmp_path):
    config = configuration(tmp_path)
    dataset = load_dataset(config)
    assert len([c for c in dataset.cases if c.split == "dev"]) == 9
    assert len([c for c in dataset.cases if c.split == "test"]) == 3
    with pytest.raises(ContractError, match="SHA-256"):
        load_dataset(replace(config, dataset_sha256="0" * 64))
    duplicate = replace(dataset.cases[0], id="leak", split="test")
    with pytest.raises(ContractError, match="leak"):
        replace(dataset, cases=dataset.cases + (duplicate,))


@pytest.mark.parametrize(
    "change", ["unknown", "bad-grade", "missing-doc", "duplicate-key", "naive-time"]
)
def test_invalid_dataset_is_rejected(tmp_path, change):
    config = configuration(tmp_path)
    data = json.loads(config.dataset_path.read_text())
    if change == "unknown":
        data["corpora"][0]["documents"][0]["secret"] = True
    elif change == "bad-grade":
        data["cases"][0]["relevance"] = {"storage@v2": True}
    elif change == "missing-doc":
        data["cases"][0]["relevance"] = {"missing@v1": 1}
    elif change == "naive-time":
        data["cases"][0]["as_of"] = "2020-01-01T00:00:00"
    raw = json.dumps(data).encode()
    if change == "duplicate-key":
        raw = raw.replace(b'"schema_version": 1', b'"schema_version": 1, "schema_version": 1')
    path = tmp_path / "data.json"
    path.write_bytes(raw)
    with pytest.raises(ContractError):
        load_dataset(
            replace(config, dataset_path=path, dataset_sha256=hashlib.sha256(raw).hexdigest())
        )


def test_config_unknown_fields_and_invalid_condition(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('credentials = "secret"')
    with pytest.raises(ContractError):
        load_config(path)
    with pytest.raises(ContractError):
        Condition("bad", Strategy.GRAPH, depth=0)


class EmptyBackend:
    prepared = PreparedCorpus("fixture", (), ())

    def __init__(self, mode="empty"):
        self.mode, self.closed = mode, False

    async def execute(self, query, budget, condition, start, end):
        # Only the core query crosses this boundary; gold is absent.
        assert not hasattr(query, "answers") and not hasattr(query, "relevance")
        if self.mode == "unsupported":
            raise ChronoRAGError(ErrorCode.UNSUPPORTED, "private error body")
        if self.mode == "failure":
            raise RuntimeError("private source text and credentials")
        if self.mode == "slow":
            await asyncio.sleep(30)
        return RetrievalResult(query.query_id, query.collection, ResultState.EMPTY)

    async def resolve(self, source, budget):
        raise AssertionError("empty result has no sources")

    async def trace(self, query_id):
        raise ChronoRAGError(ErrorCode.NOT_FOUND, "no trace in stub")

    async def close(self):
        self.closed = True


class Factory:
    def __init__(self, backend, fail=False):
        self.backend, self.fail = backend, fail

    async def create(self, corpus, directory, config):
        if self.fail:
            raise RuntimeError("private preparation error")
        return self.backend


def small(tmp_path):
    config = replace(configuration(tmp_path), conditions=(Condition("lexical", Strategy.LEXICAL),))
    dataset = load_dataset(config)
    case = Case("case", "engineering", "dev", "private question text", (("storage@v2", 1),))
    return config, replace(dataset, cases=(case,))


@pytest.mark.parametrize(
    "mode,status,score",
    [("empty", "empty", 0), ("failure", "failed", None), ("unsupported", "unsupported", None)],
)
def test_outcomes_saved_without_private_text(tmp_path, mode, status, score):
    config, dataset = small(tmp_path)
    backend = EmptyBackend(mode)
    path, report = asyncio.run(run(config, dataset, Factory(backend)))
    raw = (path / "queries.jsonl").read_text()
    row = json.loads(raw)
    assert row["status"] == status and row["metrics"]["recall"] == score
    assert "private" not in raw and "credentials" not in raw
    assert report["requested"] == 1 and backend.closed
    assert json.loads((path / "manifest.json").read_text())["state"] == report["state"]
    assert (path / "report.json").is_file()


def test_preparation_failure_accounts_for_every_job(tmp_path):
    config, dataset = small(tmp_path)
    config = replace(config, repeats=3)
    path, report = asyncio.run(run(config, dataset, Factory(EmptyBackend(), fail=True)))
    assert report["status_counts"] == {"not_run": 3}
    assert len((path / "queries.jsonl").read_text().splitlines()) == 3
    metric = report["groups"][0]["metrics"]["recall"]
    assert metric["mean"] is None and metric["failure_penalized"]["mean"] == 0


def test_run_timeout_and_cancellation_save_remaining_trials(tmp_path):
    config, dataset = small(tmp_path)
    config = replace(config, max_seconds=1, repeats=3)
    path, report = asyncio.run(run(config, dataset, Factory(EmptyBackend("slow"))))
    assert report["state"] == "timed_out" and report["requested"] == 3
    rows = [json.loads(line) for line in (path / "queries.jsonl").read_text().splitlines()]
    assert [r["status"] for r in rows] == ["cancelled", "not_run", "not_run"]


def test_repeats_are_not_independent_uncertainty_samples():
    rows = [
        {
            "condition": "c",
            "cohort": "current",
            "case": "same",
            "status": "empty",
            "elapsed_seconds": 1,
            "metrics": {"recall": v},
            "metric_eligibility": {"recall": True},
        }
        for v in (0, 1, 0)
    ]
    metric = aggregate(rows, 42)["groups"][0]["metrics"]["recall"]
    assert metric["n"] == 1 and metric["ci95"] is None


def test_cli_rejects_bad_evaluation_config_before_backend(tmp_path, capsys):
    from chronorag.cli import main

    config = tmp_path / "bad.toml"
    config.write_text('token = "must not be accepted"')

    def forbidden(settings):
        raise AssertionError("invalid config constructed an application")

    assert main(["evaluate", "--config", str(config)], application_factory=forbidden) == 2
    output = capsys.readouterr()
    assert not output.out and json.loads(output.err)["code"] == "invalid_input"
    assert main(["evaluate", "--help"], application_factory=forbidden) == 0
    capsys.readouterr()
    assert not list(tmp_path.glob("run-*"))


def test_explicit_cancellation_propagates_and_finalizes(tmp_path):
    config, dataset = small(tmp_path)
    config = replace(config, repeats=2)
    backend = EmptyBackend("slow")

    async def execute():
        task = asyncio.create_task(run(config, dataset, Factory(backend)))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(execute())
    assert backend.closed
    report = json.loads(next(tmp_path.glob("run-*/report.json")).read_text())
    assert report["state"] == "cancelled" and report["requested"] == 2


def test_answer_scoring_uses_verified_quotes_and_abstention_labels(tmp_path):
    from datetime import UTC, datetime

    from chronorag.contracts.identity import stable_id
    from chronorag.contracts.models import Answer, Chunk, Evidence, SourceRef
    from chronorag.contracts.temporal import Validity
    from chronorag.generation.contracts import AnswerResult

    config, dataset = small(tmp_path)
    config = replace(config, mode="answer")
    case = replace(dataset.cases[0], answers=("Gateway uses HydraDB.",), should_abstain=False)
    dataset = replace(dataset, cases=(case,))
    ref = SourceRef(
        "fixture", stable_id("source", "s"), stable_id("revision", "r"), stable_id("chunk", "c")
    )
    eid = stable_id("evidence", "e")
    text = "Gateway uses HydraDB."
    now = datetime(2020, 1, 1, tzinfo=UTC)

    class CitedBackend(EmptyBackend):
        prepared = PreparedCorpus("fixture", ((ref.revision_id, "storage@v2"),), ())

        async def execute(self, query, budget, condition, start, end):
            evidence = Evidence(eid, ref, text, Strategy.LEXICAL, 1, Validity(now), now)
            answer = Answer(query.query_id, json.dumps(text) + " [1]", (eid,), False)
            return AnswerResult("fixture", answer, ResultState.COMPLETE, now, now, (evidence,))

        async def resolve(self, source, budget):
            return Chunk(ref, text, 0, len(text), "fixture:v1")

    path, report = asyncio.run(run(config, dataset, Factory(CitedBackend())))
    row = json.loads((path / "queries.jsonl").read_text())
    assert report["state"] == "complete"
    for metric in ("recall", "em", "f1", "citation_validity", "abstention_accuracy"):
        assert row["metrics"][metric] == 1
    assert text not in (path / "queries.jsonl").read_text()


def public_config(tmp_path, data, format, variant):
    config = configuration(tmp_path)
    path = tmp_path / "public.json"
    raw = json.dumps(data).encode()
    path.write_bytes(raw)
    return replace(
        config,
        dataset_path=path,
        dataset_sha256=hashlib.sha256(raw).hexdigest(),
        dataset_format=format,
        dataset_variant=variant,
        case_ids=("example",),
    )


def test_hotpot_support_labels_stay_out_of_documents(tmp_path):
    row = {
        "_id": "example",
        "question": "question",
        "answer": "hidden gold answer",
        "context": [[f"title-{i}", [f"sentence-{i}"]] for i in range(10)],
        "supporting_facts": [["title-2", 0]],
    }
    config = public_config(tmp_path, [row], "hotpotqa", "distractor")
    # The hash-based split is independent of answers and supports.
    from chronorag.evaluation.datasets import _split

    dataset = load_dataset(replace(config, split=_split("example")))
    assert dataset.label_scope == "support_only" and dataset.license == "CC-BY-SA-4.0"
    assert all("hidden gold" not in d.text for c in dataset.corpora for d in c.documents)
    row["supporting_facts"][0][1] = 10
    with pytest.raises(ContractError):
        load_dataset(public_config(tmp_path, [row], "hotpotqa", "distractor"))


def test_longmemeval_turn_labels_removed_and_oracle_restricted(tmp_path):
    row = {
        "question_id": "example",
        "question": "question",
        "answer": "hidden gold answer",
        "haystack_sessions": [
            [{"role": "user", "content": "ordinary conversation", "has_answer": True}]
        ],
        "haystack_session_ids": ["s1"],
        "haystack_dates": ["2024/01/01"],
        "answer_session_ids": ["s1"],
    }
    config = public_config(tmp_path, [row], "longmemeval", "s-cleaned")
    from chronorag.evaluation.datasets import _split

    dataset = load_dataset(replace(config, split=_split("example")))
    assert "has_answer" not in dataset.corpora[0].documents[0].text
    assert "hidden gold" not in dataset.corpora[0].documents[0].text
    assert not dataset.corpora[0].documents[0].facts
    with pytest.raises(ContractError, match="oracle"):
        load_dataset(replace(config, dataset_variant="oracle"))
