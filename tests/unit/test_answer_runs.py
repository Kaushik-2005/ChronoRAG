"""Answer run interruption and ownership without network or optional packages."""

import asyncio
from types import SimpleNamespace

import pytest

from apps.codeatlas.answer_config import Question
from apps.codeatlas.answer_runs import read, run, save
from chronorag.app import Application
from chronorag.config import Settings
from chronorag.contracts.budgets import ExecutionBudget
from chronorag.errors import ContractError
from chronorag.generation.contracts import GenerationPolicy


def test_injected_provider_pair_and_caller_ownership(tmp_path):
    settings = Settings("test", tmp_path / "sources.sqlite3", None, "", graph_required=False)

    class Provider:
        closed = False

        async def close(self):
            self.closed = True

    provider = Provider()
    with pytest.raises(ContractError, match="counter"):
        Application(settings, completion_provider=provider)
    app = Application(settings, completion_provider=provider, token_counter=object())
    asyncio.run(app.close())
    assert not provider.closed


def configure(tmp_path, monkeypatch):
    from apps.codeatlas import answer_runs
    from chronorag.adapters import evaluation

    monkeypatch.setenv("CHRONORAG_EVALUATION_ISOLATED", "1")
    monkeypatch.setenv("CHRONORAG_HYDRADB_URI", "bolt://127.0.0.1:17687")
    monkeypatch.setenv("CHRONORAG_HYDRADB_TOKEN", "synthetic-placeholder")
    monkeypatch.setattr(answer_runs, "version", lambda name: "synthetic-test")

    class App:
        closed = False

        def __init__(self, settings, **kwargs):
            self.settings = settings
            self.sources = self

        async def snapshot_token(self, collection):
            return "fixed"

        async def close(self):
            App.closed = True

    monkeypatch.setattr(answer_runs, "Application", App)
    monkeypatch.setattr(evaluation, "ApplicationBackendFactory", lambda **kwargs: None)

    async def preflight(*args):
        return None

    async def publish(plan, settings, directory):
        directory.mkdir()
        save(directory / "catalog.json", {})
        return {"state": "complete"}

    monkeypatch.setattr(answer_runs, "preflight", preflight)
    monkeypatch.setattr(answer_runs, "publish", publish)
    gold = {
        "question": "q",
        "reference_answer": "a",
        "required_claims": ["a"],
        "response_mode": "answer",
        "should_abstain": False,
        "category": "dependency",
        "evidence": [],
    }
    config = SimpleNamespace(
        root=tmp_path,
        data={
            "max_provider_calls": 80,
            "max_batch_seconds": 7200,
            "minimum_request_interval_seconds": 35,
            "ingestion_config": "unused",
        },
        gold={"one": gold, "two": gold},
        questions=(Question("one", "q1", True), Question("two", "q2", True)),
        diagnostics=SimpleNamespace(cases=(), sha256="synthetic"),
        diagnostic_config=SimpleNamespace(config_sha256="synthetic"),
        budget=ExecutionBudget(),
        generation=GenerationPolicy(max_corrections=0),
    )
    return config, App


def test_failed_query_keeps_unrun_and_exclusive_output(tmp_path, monkeypatch):
    from apps.codeatlas import answer_runs

    config, app = configure(tmp_path, monkeypatch)
    calls = []

    async def failed(application, identifier, question, *args, **kwargs):
        calls.append((identifier, question))
        return {
            "case_id": identifier,
            "suite": "requests",
            "backend": "injected_test",
            "status": "failed",
            "answer": None,
            "error_code": "budget_exhausted",
            "ranked_evidence": [],
            "audit_error_code": None,
            "cancelled": False,
        }

    monkeypatch.setattr(answer_runs, "execute", failed)
    directory = tmp_path / "run"
    result = asyncio.run(run(config, directory, provider=object(), counter=object()))
    assert result["state"] == "stopped_after_error"
    assert app.closed and calls == [("one", "q1")]
    rows = read(directory / "records.json")
    assert [r["status"] for r in rows] == ["failed", "unrun"]
    original = (directory / "records.json").read_bytes()
    with pytest.raises(FileExistsError):
        asyncio.run(run(config, directory, provider=object(), counter=object()))
    assert (directory / "records.json").read_bytes() == original


def test_cancellation_preserves_unrun_and_manifest(tmp_path, monkeypatch):
    from apps.codeatlas import answer_runs

    config, app = configure(tmp_path, monkeypatch)

    async def cancel_sleep(seconds):
        raise asyncio.CancelledError

    monkeypatch.setattr(answer_runs.asyncio, "sleep", cancel_sleep)
    directory = tmp_path / "run"
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(run(config, directory, provider=object(), counter=object()))
    assert read(directory / "manifest.json")["state"] == "cancelled"
    assert all(r["status"] == "unrun" for r in read(directory / "records.json"))
    assert app.closed


@pytest.mark.parametrize(
    "state,exit_code", [("cancelled", 130), ("stopped_after_error", 7), ("completed_schedule", 0)]
)
def test_answer_cli_execution_exit_states(tmp_path, monkeypatch, capsys, state, exit_code):
    from apps.codeatlas import answer_config, answer_runs
    from apps.codeatlas.__main__ import main

    monkeypatch.setattr(answer_config, "load", lambda *args: None)

    async def result(*args):
        return {"state": state, "milestone_gate": "open"}

    monkeypatch.setattr(answer_runs, "run", result)
    assert (
        main(["answer-run", "--config", "unused", "--output", str(tmp_path / "run")]) == exit_code
    )
    assert read_stdout(capsys)["state"] == state


def read_stdout(capsys):
    import json

    return json.loads(capsys.readouterr().out)
