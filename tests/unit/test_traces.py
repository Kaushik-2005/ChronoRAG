import asyncio
import json
from dataclasses import replace
from hashlib import sha256

import pytest

from chronorag.adapters.json_traces import JsonTraceStore
from chronorag.app import Application
from chronorag.cli import main
from chronorag.config import Settings, load_settings
from chronorag.contracts.budgets import BudgetTracker
from chronorag.contracts.models import (
    ExecutionPlan,
    PlanStep,
    Query,
    ResultState,
    RetrievalResult,
    Strategy,
)
from chronorag.errors import ChronoRAGError, ContractError, ErrorCode
from chronorag.observability.traces import RunState, TraceRecorder, dump_trace, load_trace


def trace(query_id="trace-id"):
    query = Query(query_id, "demo", "private question text", Strategy.LEXICAL)
    recorder = TraceRecorder(query)
    recorder.plan(ExecutionPlan(query, (PlanStep("primary", Strategy.LEXICAL, query.text),)))
    return recorder.trace


def test_trace_round_trip_has_no_question_or_source_text():
    value = trace()
    encoded = dump_trace(value)
    assert "private question text" not in encoded
    assert load_trace(encoded) == value


@pytest.mark.parametrize(
    "change",
    [
        lambda data: data.update(query="private text"),
        lambda data: data.update(schema_version=2),
        lambda data: data.update(elapsed_seconds=float("nan")),
        lambda data: data.update(ended_at=False),
        lambda data: data["steps"][0].update(depends_on="a"),
        lambda data: data["steps"][0].update(error_codes=["unknown"]),
        lambda data: data["usage"].update(tokens=-1),
        lambda data: data["steps"][0].update(resource="private backend text"),
    ],
)
def test_invalid_trace_is_rejected(change):
    data = json.loads(dump_trace(trace()))
    change(data)
    with pytest.raises(ContractError):
        load_trace(json.dumps(data))


def test_duplicate_fields_and_oversized_trace_are_rejected():
    encoded = dump_trace(trace())
    with pytest.raises(ContractError):
        load_trace('{"schema_version":1,' + encoded[1:])
    with pytest.raises(ContractError):
        load_trace(" " * 1_048_577)


def test_trace_store_hashes_ids_and_reserves_existing_ids(tmp_path):
    async def run():
        store = JsonTraceStore(tmp_path)
        value = trace("../../outside")
        await store.write(value, initial=True)
        assert await store.read(value.query_id) == value
        assert list(tmp_path.iterdir()) == [
            tmp_path / f"{sha256(value.query_id.encode()).hexdigest()}.json"
        ]
        with pytest.raises(ChronoRAGError) as caught:
            await store.write(value, initial=True)
        assert caught.value.code is ErrorCode.CONFLICT
        finished = replace(value, state=RunState.EMPTY)
        await store.write(finished)
        assert await store.read(value.query_id) == finished
        with pytest.raises(ChronoRAGError) as caught:
            await store.read("missing")
        assert caught.value.code is ErrorCode.NOT_FOUND

    asyncio.run(run())


def test_trace_command_needs_no_backend_configuration(tmp_path, capsys):
    value = trace()
    asyncio.run(JsonTraceStore(tmp_path).write(value, initial=True))

    def forbidden(settings):
        raise AssertionError("trace constructed a backend")

    assert (
        main(["trace", value.query_id, "--trace-dir", str(tmp_path)], application_factory=forbidden)
        == 0
    )
    captured = capsys.readouterr()
    assert not captured.err
    assert load_trace(captured.out) == value


def test_trace_directory_configuration_precedence(tmp_path):
    config = tmp_path / "config.toml"
    config.write_text('[chronorag]\nledger="x"\ntrace_dir="file-traces"\n')
    options = dict(
        collection="demo",
        ledger=None,
        hydradb_uri=None,
        config_path=str(config),
        require_graph=False,
    )
    settings = load_settings(**options, environment={"CHRONORAG_TRACE_DIR": "env-traces"})
    assert settings.trace_dir.name == "env-traces"
    assert (
        load_settings(**options, environment={}, trace_dir="flag-traces").trace_dir.name
        == "flag-traces"
    )
    with pytest.raises(ContractError):
        load_settings(**options, environment={}, trace_dir="")


class TestApplication(Application):
    __test__ = False

    def __init__(self, settings):
        super().__init__(settings)
        self.dispatched = []
        self.started = asyncio.Event()
        self.block = False

    async def _retrieve_strategy(self, query, budget, **options):
        self.dispatched.append(query.strategy)
        self.started.set()
        if self.block:
            await asyncio.Event().wait()
        if query.strategy is Strategy.DENSE:
            raise ChronoRAGError(ErrorCode.BACKEND_FAILURE, "private backend text")
        return RetrievalResult(query.query_id, query.collection, ResultState.EMPTY)


def settings(tmp_path):
    return Settings(
        "demo",
        tmp_path / "sources.sqlite3",
        None,
        "private-token",
        graph_required=False,
        trace_dir=tmp_path / "traces",
    )


def test_application_persists_degraded_and_planning_failure_traces(tmp_path):
    async def run():
        app = TestApplication(settings(tmp_path))
        query = Query("fallback", "demo", "Explain the purpose of the engine")
        result = await app.retrieve(query, BudgetTracker(query.budget))
        assert result.state is ResultState.PARTIAL
        store = JsonTraceStore(app.settings.trace_dir)
        value = await store.read(query.query_id)
        assert value.state is RunState.PARTIAL
        assert value.usage.retries == 1
        encoded = dump_trace(value)
        for private in (query.text, "private backend text", "private-token"):
            assert private not in encoded
        with pytest.raises(ChronoRAGError) as caught:
            await app.retrieve(query, BudgetTracker(query.budget))
        assert caught.value.code is ErrorCode.CONFLICT
        assert len(app.dispatched) == 2
        ambiguous = replace(query, query_id="ambiguous", text="What was used before release?")
        with pytest.raises(ContractError):
            await app.retrieve(ambiguous, BudgetTracker(ambiguous.budget))
        value = await store.read(ambiguous.query_id)
        assert value.state is RunState.FAILED and value.reason == "planning_failed"

    asyncio.run(run())


def test_application_persists_cancelled_trace(tmp_path):
    async def run():
        app = TestApplication(settings(tmp_path))
        app.block = True
        query = Query("cancel", "demo", "x", Strategy.LEXICAL)
        task = asyncio.create_task(app.retrieve(query, BudgetTracker(query.budget)))
        await app.started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        value = await JsonTraceStore(app.settings.trace_dir).read(query.query_id)
        assert value.state is RunState.CANCELLED

    asyncio.run(run())
