"""Real planner-to-adapter acceptance with synthetic data and cached weights."""

import json
import os
import uuid
from pathlib import Path

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.network, pytest.mark.credentials]


def test_auto_routes_and_missing_model_fallback_have_inspectable_traces(
    tmp_path, monkeypatch, capsys
):
    uri = os.getenv("CHRONORAG_TEST_HYDRADB_URI")
    token = os.getenv("CHRONORAG_TEST_HYDRADB_TOKEN")
    cache = os.getenv("CHRONORAG_TEST_MODEL_CACHE")
    if not uri or not token or not cache or os.getenv("CHRONORAG_TEST_ISOLATED") != "1":
        pytest.skip("set isolated HydraDB test settings and the pinned model cache")
    pytest.importorskip("selfgraph")
    pytest.importorskip("sentence_transformers")
    pytest.importorskip("qdrant_client")
    from chronorag.cli import main

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("CHRONORAG_HYDRADB_TOKEN", token)
    monkeypatch.setenv("CHRONORAG_TRACE_DIR", str(tmp_path / "traces"))
    collection = f"m4-{uuid.uuid4().hex[:16]}"
    options = [
        "--collection",
        collection,
        "--ledger",
        str(tmp_path / "ledger.sqlite3"),
        "--hydradb-uri",
        uri,
        "--timeout",
        "120",
    ]
    path = tmp_path / "recovery.txt"
    source_text = "Use the recovery email to reset your password. Ann works at Acme."
    path.write_text(source_text, encoding="utf-8")
    assert main(["ingest", str(path), "--revision", "fixture:v1", *options]) == 0
    capsys.readouterr()

    for query_id, question, expected, extra in (
        ("lexical", "recovery email", "lexical", []),
        ("semantic", "How can I recover forgotten login credentials?", "dense", []),
        ("hybrid", "Compare password recovery choices", "hybrid", []),
        ("graph", "Ann works at Acme", "graph", []),
        ("temporal", "Ann", "temporal", ["--as-of", "2021-01-01T00:00:00Z"]),
    ):
        status = main(
            [
                "retrieve",
                question,
                "--strategy",
                "auto",
                "--query-id",
                query_id,
                "--model-cache",
                cache,
                *extra,
                *options,
            ]
        )
        captured = capsys.readouterr()
        assert status in {0, 7}, captured
        assert token not in captured.err
        result = json.loads(captured.out)
        assert result["collection"] == collection
        if expected in {"lexical", "dense", "hybrid"}:
            assert result["evidence"]
            assert all(e["strategy"] == expected for e in result["evidence"])
        assert main(["trace", query_id]) == 0
        raw_trace = capsys.readouterr().out
        value = json.loads(raw_trace)
        assert value["collection"] == collection
        assert value["steps"][0]["strategy"] == expected
        assert value["steps"][0]["state"] in {"complete", "partial", "empty"}
        assert value["usage"]["retries"] == 0
        assert question not in raw_trace
        assert source_text not in raw_trace and token not in raw_trace

    missing_cache = str(Path(tmp_path / "missing-model"))
    question = "How can I reset the password with recovery email?"
    assert (
        main(
            [
                "retrieve",
                question,
                "--strategy",
                "auto",
                "--query-id",
                "fallback",
                "--model-cache",
                missing_cache,
                *options,
            ]
        )
        == 7
    )
    result = json.loads(capsys.readouterr().out)
    assert result["state"] == "partial" and result["evidence"]
    assert all(item["strategy"] == "lexical" for item in result["evidence"])
    assert result["diagnostics"][0]["code"] == "not_found"
    assert main(["trace", "fallback"]) == 0
    value = json.loads(capsys.readouterr().out)
    assert [step["state"] for step in value["steps"]] == ["failed", "complete"]
    assert value["usage"]["retries"] == 1
    assert (
        main(
            [
                "retrieve",
                question,
                "--strategy",
                "dense",
                "--query-id",
                "override",
                "--model-cache",
                missing_cache,
                *options,
            ]
        )
        == 3
    )
    captured = capsys.readouterr()
    assert not captured.out and json.loads(captured.err)["code"] == "not_found"
    assert main(["trace", "override"]) == 0
    value = json.loads(capsys.readouterr().out)
    assert value["reason"] == "explicit_override"
    assert len(value["steps"]) == 1 and value["usage"]["retries"] == 0
