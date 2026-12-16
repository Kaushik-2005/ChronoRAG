"""Real HydraDB and cached tokenizer with a mocked Groq HTTP boundary."""

import json
import os
import uuid

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.network, pytest.mark.credentials]


def test_ask_cli_and_answer_trace_with_real_hydradb(tmp_path, monkeypatch, capsys):
    uri, token = os.getenv("CHRONORAG_TEST_HYDRADB_URI"), os.getenv("CHRONORAG_TEST_HYDRADB_TOKEN")
    cache = os.getenv("CHRONORAG_TEST_TOKENIZER_CACHE")
    if not uri or not token or not cache or os.getenv("CHRONORAG_TEST_ISOLATED") != "1":
        pytest.skip("set isolated HydraDB settings and the prepared tokenizer cache")
    pytest.importorskip("groq")
    pytest.importorskip("selfgraph")
    import httpx
    from groq import AsyncGroq

    from chronorag.adapters.groq_generation import GPTOSSTokenCounter, GroqCompletionProvider
    from chronorag.app import Application
    from chronorag.cli import main
    from chronorag.generation.contracts import MODEL_ID
    from chronorag.generation.serialization import load_answer

    monkeypatch.setenv("CHRONORAG_TOKENIZER_CACHE", cache)
    monkeypatch.setenv("GROQ_API_KEY", "synthetic-test-key")
    monkeypatch.setenv("CHRONORAG_HYDRADB_TOKEN", token)
    monkeypatch.setenv("CHRONORAG_TRACE_DIR", str(tmp_path / "traces"))
    counter = GPTOSSTokenCounter()
    requests, invalid = [], [False]

    def handle(request):
        requests.append(request)
        body = json.loads(request.content)
        document = json.loads(body["messages"][1]["content"])["evidence"][0]
        draft = {
            "abstained": False,
            "reason": "none",
            "claims": [
                {
                    "evidence_id": document["id"],
                    "quote": "A fabricated claim." if invalid[0] else document["text"],
                }
            ],
        }
        return httpx.Response(
            200,
            json={
                "id": "fixture",
                "created": 1,
                "object": "chat.completion",
                "model": MODEL_ID,
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": json.dumps(draft)},
                    }
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70},
            },
        )

    def factory(settings):
        app = Application(settings)
        app._counter = counter
        app._groq = GroqCompletionProvider(
            "synthetic-test-key",
            counter,
            client=AsyncGroq(
                api_key="synthetic-test-key",
                base_url="https://api.groq.com",
                http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)),
            ),
        )
        return app

    collection = f"m5-ask-{uuid.uuid4().hex[:12]}"
    options = [
        "--collection",
        collection,
        "--ledger",
        str(tmp_path / "ledger.sqlite3"),
        "--hydradb-uri",
        uri,
    ]
    path = tmp_path / "note.txt"
    path.write_text("Ann works at Acme.", encoding="utf-8")
    assert main(["ingest", str(path), "--revision", "fixture:v1", *options]) == 0
    capsys.readouterr()
    ask_options = ["--strategy", "lexical", "--corrections", "0", *options]
    assert (
        main(["ask", "Acme", "--query-id", "answer", *ask_options], application_factory=factory)
        == 0
    )
    captured = capsys.readouterr()
    result = load_answer(captured.out)
    assert not captured.err and not result.answer.abstained
    assert result.answer.text == '"Ann works at Acme." [1]'
    assert result.evidence[0].source.collection == collection and result.unknown_validity
    assert len(requests) == 1
    assert main(["trace", "answer"]) == 0
    encoded = capsys.readouterr().out
    trace = json.loads(encoded)
    assert trace["kind"] == "answer_trace" and trace["model"] == MODEL_ID
    assert trace["execution"]["collection"] == collection
    assert "Ann works at Acme." not in encoded and "synthetic-test-key" not in encoded
    assert (
        main(["ask", "Acme", "--query-id", "answer", *ask_options], application_factory=factory)
        == 9
    )
    capsys.readouterr()
    assert len(requests) == 1
    assert (
        main(
            ["ask", "zzzznomatch", "--query-id", "empty", *ask_options], application_factory=factory
        )
        == 0
    )
    assert load_answer(capsys.readouterr().out).answer.abstained and len(requests) == 1
    invalid[0] = True
    assert (
        main(["ask", "Acme", "--query-id", "invalid", *ask_options], application_factory=factory)
        == 7
    )
    assert load_answer(capsys.readouterr().out).answer.reason == "invalid_citation"
