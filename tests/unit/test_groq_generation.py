import asyncio
import json

import pytest

pytest.importorskip("groq")
pytest.importorskip("tokenizers")

import httpx  # noqa: E402
from groq import AsyncGroq  # noqa: E402

from chronorag.adapters.groq_generation import (  # noqa: E402
    TOKENIZER_FILENAME,
    GPTOSSTokenCounter,
    GroqCompletionProvider,
)
from chronorag.contracts.budgets import BudgetTracker, ExecutionBudget  # noqa: E402
from chronorag.errors import BudgetExceeded, ChronoRAGError, ContractError, ErrorCode  # noqa: E402
from chronorag.generation.contracts import MODEL_ID  # noqa: E402


class Counter:
    def count(self, text):
        return 100


def payload():
    return {
        "id": "fixture",
        "object": "chat.completion",
        "created": 1,
        "model": MODEL_ID,
        "choices": [
            {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "{}"}}
        ],
        "usage": {"prompt_tokens": 20, "completion_tokens": 12, "total_tokens": 32},
    }


async def call(provider, budget):
    return await provider.complete(
        system="synthetic system",
        user="synthetic question",
        schema={"type": "object", "properties": {}, "required": [], "additionalProperties": False},
        max_output_tokens=1024,
        budget=budget,
    )


def test_request_uses_pinned_model_strict_schema_and_no_fallback():
    async def run():
        requests = []

        def handle(request):
            requests.append(request)
            return httpx.Response(200, json=payload())

        client = AsyncGroq(
            api_key="synthetic-key",
            base_url="https://api.groq.com",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)),
        )
        provider = GroqCompletionProvider("synthetic-key", Counter(), client=client)
        budget = BudgetTracker(ExecutionBudget())
        try:
            response = await call(provider, budget)
            data = json.loads(requests[0].content)
            assert data["model"] == MODEL_ID and data["stream"] is False
            assert data["max_completion_tokens"] == 1024 and data["reasoning_effort"] == "low"
            assert data["response_format"]["json_schema"]["strict"] is True
            assert "tools" not in data and "models" not in data and data["store"] is False
            assert str(requests[0].url) == "https://api.groq.com/openai/v1/chat/completions"
            assert response.prompt_tokens == 20 and response.completion_tokens == 12
            assert budget.usage.calls == 1 and budget.usage.tokens == 100 + 512 + 1024
        finally:
            await provider.close()
        assert client.is_closed()

    asyncio.run(run())


@pytest.mark.parametrize(
    "status,code",
    [
        (400, ErrorCode.UNSUPPORTED),
        (401, ErrorCode.INVALID_INPUT),
        (403, ErrorCode.INVALID_INPUT),
        (404, ErrorCode.UNSUPPORTED),
        (429, ErrorCode.BUDGET_EXHAUSTED),
        (500, ErrorCode.BACKEND_FAILURE),
    ],
)
def test_error_mapping_is_safe_and_sdk_does_not_retry(status, code):
    async def run():
        requests = []

        def handle(request):
            requests.append(request)
            return httpx.Response(status, json={"error": {"message": "private provider text"}})

        client = AsyncGroq(
            api_key="synthetic-key",
            base_url="https://api.groq.com",
            max_retries=2,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)),
        )
        provider = GroqCompletionProvider("synthetic-key", Counter(), client=client)
        budget = BudgetTracker(ExecutionBudget())
        try:
            with pytest.raises(ChronoRAGError) as caught:
                await call(provider, budget)
            assert caught.value.code is code
            assert "private provider text" not in str(caught.value)
            assert caught.value.__cause__ is not None and len(requests) == 1
            assert budget.usage.calls == 1 and budget.usage.tokens > 0
        finally:
            await provider.close()

    asyncio.run(run())


@pytest.mark.parametrize(
    "change,code",
    [
        (lambda row: row.update(model="another-model"), ErrorCode.BACKEND_FAILURE),
        (lambda row: row.update(usage=None), ErrorCode.BACKEND_FAILURE),
        (lambda row: row["choices"][0].update(finish_reason="length"), ErrorCode.BUDGET_EXHAUSTED),
        (lambda row: row["usage"].update(prompt_tokens=10000), ErrorCode.BUDGET_EXHAUSTED),
        (lambda row: row["choices"][0]["message"].update(content=None), ErrorCode.BACKEND_FAILURE),
    ],
)
def test_incomplete_or_unaccounted_responses_fail(change, code):
    async def run():
        data = payload()
        change(data)
        client = AsyncGroq(
            api_key="synthetic-key",
            base_url="https://api.groq.com",
            http_client=httpx.AsyncClient(
                transport=httpx.MockTransport(lambda request: httpx.Response(200, json=data))
            ),
        )
        provider = GroqCompletionProvider("synthetic-key", Counter(), client=client)
        try:
            with pytest.raises(ChronoRAGError) as caught:
                await call(provider, BudgetTracker(ExecutionBudget()))
            assert caught.value.code is code
        finally:
            await provider.close()

    asyncio.run(run())


def test_budget_rejection_happens_before_network_dispatch():
    async def run():
        def forbidden(request):
            raise AssertionError("budget rejection dispatched a request")

        client = AsyncGroq(
            api_key="synthetic-key",
            base_url="https://api.groq.com",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(forbidden)),
        )
        provider = GroqCompletionProvider("synthetic-key", Counter(), client=client)
        budget = BudgetTracker(ExecutionBudget(max_tokens=100))
        try:
            with pytest.raises(BudgetExceeded):
                await call(provider, budget)
            assert budget.usage.calls == 0 and budget.usage.tokens == 0
        finally:
            await provider.close()

    asyncio.run(run())


def test_timeout_and_cancellation_propagate():
    async def run():
        started, drained = asyncio.Event(), asyncio.Event()

        async def block(request):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                drained.set()

        client = AsyncGroq(
            api_key="synthetic-key",
            base_url="https://api.groq.com",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(block)),
        )
        provider = GroqCompletionProvider("synthetic-key", Counter(), client=client)
        try:
            task = asyncio.create_task(call(provider, BudgetTracker(ExecutionBudget())))
            await started.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert drained.is_set()
            with pytest.raises(ChronoRAGError) as caught:
                await call(provider, BudgetTracker(ExecutionBudget(timeout_seconds=0.03)))
            assert caught.value.code is ErrorCode.TIMEOUT
        finally:
            await provider.close()

    asyncio.run(run())


def test_tokenizer_missing_and_corrupt_assets_fail_without_download(tmp_path, monkeypatch):
    monkeypatch.setenv("CHRONORAG_TOKENIZER_CACHE", str(tmp_path))
    with pytest.raises(ChronoRAGError) as caught:
        GPTOSSTokenCounter()
    assert caught.value.code is ErrorCode.NOT_FOUND
    (tmp_path / TOKENIZER_FILENAME).write_text("corrupt")
    with pytest.raises(ContractError, match="integrity"):
        GPTOSSTokenCounter()


@pytest.mark.parametrize(
    "key,expected", [("", ErrorCode.INVALID_INPUT), ("synthetic-private-key", ErrorCode.NOT_FOUND)]
)
def test_ask_configuration_failures_are_traced_before_backend_dispatch(
    tmp_path, monkeypatch, key, expected
):
    from chronorag.adapters.json_traces import JsonTraceStore, dump_record
    from chronorag.app import Application
    from chronorag.config import Settings
    from chronorag.contracts.models import Query, Strategy
    from chronorag.observability.answers import AnswerTrace
    from chronorag.observability.traces import RunState

    monkeypatch.setenv("CHRONORAG_TOKENIZER_CACHE", str(tmp_path / "missing-cache"))

    async def run():
        app = Application(
            Settings(
                "demo",
                tmp_path / "ledger.sqlite3",
                None,
                "",
                graph_required=False,
                trace_dir=tmp_path / "traces",
                groq_api_key=key,
            )
        )
        request = Query("configuration", "demo", "private question text", Strategy.DENSE)
        try:
            with pytest.raises(ChronoRAGError) as caught:
                await app.ask(request, BudgetTracker(request.budget))
            assert caught.value.code is expected
            assert app._projection is None and app._groq is None
            trace = await JsonTraceStore(app.settings.trace_dir).read(request.query_id)
            assert isinstance(trace, AnswerTrace) and trace.execution.state is RunState.FAILED
            assert trace.execution.error_codes == (expected,)
            assert request.text not in dump_record(
                trace
            ) and "synthetic-private-key" not in dump_record(trace)
            with pytest.raises(ChronoRAGError) as caught:
                await app.ask(request, BudgetTracker(request.budget))
            assert caught.value.code is ErrorCode.CONFLICT
        finally:
            await app.close()

    asyncio.run(run())
