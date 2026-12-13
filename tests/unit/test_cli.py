import json
from pathlib import Path

import pytest

from chronorag.cli import main
from chronorag.config import load_settings
from chronorag.contracts.models import Diagnostic, ResultState, RetrievalResult
from chronorag.errors import ChronoRAGError, ContractError, ErrorCode


class App:
    def __init__(self, settings):
        self.settings = settings
        self.closed = False
        self.failure = None
        self.partial = False

    async def retrieve(self, query, budget, **options):
        if self.failure:
            raise ChronoRAGError(self.failure, "synthetic safe error")
        return RetrievalResult(
            query.query_id,
            query.collection,
            ResultState.PARTIAL if self.partial else ResultState.EMPTY,
            diagnostics=(Diagnostic(ErrorCode.PARTIAL_WRITE, "publication"),)
            if self.partial
            else (),
        )

    async def close(self):
        self.closed = True


@pytest.fixture
def configured(monkeypatch, tmp_path):
    monkeypatch.setenv("CHRONORAG_LEDGER", str(tmp_path / "sources.sqlite3"))
    monkeypatch.setenv("CHRONORAG_HYDRADB_URI", "bolt://127.0.0.1:17687")
    monkeypatch.setenv("CHRONORAG_HYDRADB_TOKEN", "private-synthetic-test-token")


def test_help_does_not_construct_an_application(capsys):
    def forbidden(settings):
        raise AssertionError("help constructed an application")

    assert main(["--help"], application_factory=forbidden) == 0
    assert "retrieve" in capsys.readouterr().out


def test_cli_machine_output_and_scope(configured, capsys):
    apps = []

    def factory(settings):
        app = App(settings)
        apps.append(app)
        return app

    assert (
        main(
            ["retrieve", "Acme", "--collection", "demo", "--query-id", "q1"],
            application_factory=factory,
        )
        == 0
    )
    captured = capsys.readouterr()
    assert not captured.err
    result = json.loads(captured.out)
    assert result["kind"] == "retrieval_result"
    assert result["query_id"] == "q1"
    assert result["collection"] == "demo"
    assert result["state"] == "empty"
    assert apps[0].closed
    assert "private-synthetic-test-token" not in repr(apps[0].settings)


@pytest.mark.parametrize(
    "options",
    [
        [],
        ["--collection", "../demo"],
        ["--collection", "demo", "--limit", "0"],
        ["--collection", "demo", "--depth", "5"],
        ["--collection", "demo", "--as-of", "2026-01-01"],
        ["--collection", "demo", "--from-entity", "entity:missing"],
        ["--collection", "demo", "--unknown-option"],
        ["--collection", "demo", "--max-calls", "0"],
        ["--collection", "demo", "--max-retries", "-1"],
        ["--collection", "demo", "--max-nodes", "0"],
        ["--collection", "demo", "--step-timeout", "nan"],
        ["--collection", "demo", "--concurrency", "0"],
    ],
)
def test_invalid_options_do_not_reach_application(configured, capsys, options):
    def forbidden(settings):
        raise AssertionError("invalid input constructed an application")

    assert main(["retrieve", "Acme", *options], application_factory=forbidden) == 2
    captured = capsys.readouterr()
    assert not captured.out
    assert captured.err
    assert "private-synthetic-test-token" not in captured.err


def test_auto_strategy_reaches_application(configured, capsys):
    assert (
        main(
            ["retrieve", "Acme", "--collection", "demo", "--strategy", "auto"],
            application_factory=App,
        )
        == 0
    )
    output = capsys.readouterr()
    assert not output.err
    assert json.loads(output.out)["state"] == "empty"


@pytest.mark.parametrize(
    "error,exit_code",
    [
        (ErrorCode.NOT_FOUND, 3),
        (ErrorCode.UNSUPPORTED, 4),
        (ErrorCode.TIMEOUT, 5),
        (ErrorCode.BACKEND_FAILURE, 6),
        (ErrorCode.PARTIAL_WRITE, 7),
        (ErrorCode.BUDGET_EXHAUSTED, 8),
        (ErrorCode.CONFLICT, 9),
    ],
)
def test_error_codes_and_safe_stderr(configured, capsys, error, exit_code):
    apps = []

    def factory(settings):
        app = App(settings)
        app.failure = error
        apps.append(app)
        return app

    assert (
        main(["retrieve", "Acme", "--collection", "demo"], application_factory=factory) == exit_code
    )
    output = capsys.readouterr()
    assert not output.out
    assert json.loads(output.err)["code"] == error.value
    assert apps[0].closed


def test_partial_result_stays_on_stdout_with_partial_exit_code(configured, capsys):
    def factory(settings):
        app = App(settings)
        app.partial = True
        return app

    assert main(["retrieve", "Acme", "--collection", "demo"], application_factory=factory) == 7
    output = capsys.readouterr()
    assert not output.err
    assert json.loads(output.out)["state"] == "partial"


def test_config_precedence_and_secret_rejection(tmp_path):
    config = tmp_path / "config.toml"
    config.write_text('[chronorag]\nledger="file.sqlite3"\nhydradb_uri="bolt://file:7687"\n')
    environment = {
        "CHRONORAG_LEDGER": "env.sqlite3",
        "CHRONORAG_HYDRADB_URI": "bolt://env:7687",
        "CHRONORAG_HYDRADB_TOKEN": "synthetic-token",
    }
    settings = load_settings(
        collection="demo",
        ledger="flag.sqlite3",
        hydradb_uri=None,
        config_path=str(config),
        environment=environment,
    )
    assert settings.ledger == Path("flag.sqlite3").resolve()
    assert settings.hydradb_uri == "bolt://env:7687"
    with pytest.raises(ContractError):
        load_settings(collection="demo", ledger="", hydradb_uri=None, environment=environment)
    with pytest.raises(ContractError):
        load_settings(
            collection="demo", ledger="x", hydradb_uri="bolt://127.0.0.1:0", environment=environment
        )
    config.write_text('[chronorag]\ntoken="do-not-store-secrets-here"\n')
    with pytest.raises(ContractError):
        load_settings(
            collection="demo",
            ledger=None,
            hydradb_uri=None,
            config_path=str(config),
            environment=environment,
        )
    with pytest.raises(ContractError):
        load_settings(
            collection="demo",
            ledger="x",
            hydradb_uri="bolt://user:password@host:7687",
            environment=environment,
        )
