"""Real Requests/HydraDB orchestration with an injected provider, not a quality run."""

import asyncio
import json
import os
from pathlib import Path

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.network, pytest.mark.credentials]
ROOT = Path(__file__).resolve().parents[2]


def test_requests_answer_run_source_audit_and_controlled_conflict(tmp_path, monkeypatch):
    uri, token = os.getenv("CHRONORAG_TEST_HYDRADB_URI"), os.getenv("CHRONORAG_TEST_HYDRADB_TOKEN")
    if (
        not uri
        or not token
        or os.getenv("CHRONORAG_TEST_ISOLATED") != "1"
        or os.getenv("CHRONORAG_TEST_REQUESTS_ANSWERS") != "1"
    ):
        pytest.skip(
            "set isolated HydraDB settings and CHRONORAG_TEST_REQUESTS_ANSWERS=1 "
            "with retained Requests sources and tokenizer cache"
        )
    pytest.importorskip("selfgraph")
    pytest.importorskip("groq")
    from apps.codeatlas.answer_config import load
    from apps.codeatlas.answer_runs import read, run
    from chronorag.adapters.groq_generation import GPTOSSTokenCounter
    from chronorag.contracts.budgets import Usage
    from chronorag.generation.contracts import Completion

    monkeypatch.setenv("CHRONORAG_HYDRADB_URI", uri)
    monkeypatch.setenv("CHRONORAG_HYDRADB_TOKEN", token)
    monkeypatch.setenv("CHRONORAG_EVALUATION_ISOLATED", "1")
    # The factory still requires its explicit answer-mode guard. No Groq is called.
    monkeypatch.setenv("CHRONORAG_EVALUATION_GROQ_FREE", "1")

    class Provider:
        async def complete(self, *, system, user, schema, max_output_tokens, budget):
            payload = json.loads(user)
            assert set(payload) == {"question", "as_of", "known_at", "evidence"}
            assert all(set(e) == {"id", "text", "path"} for e in payload["evidence"])
            assert max_output_tokens == 1024
            budget.reserve(Usage(calls=1, tokens=30))
            first = payload["evidence"][0]
            quote = first["text"].strip()[:500]
            return Completion(
                json.dumps(
                    {
                        "abstained": False,
                        "reason": "none",
                        "claims": [{"evidence_id": first["id"], "quote": quote}],
                    }
                ),
                10,
                20,
            )

    configuration = load(ROOT / "experiments/configs/requests-answers-v1.json", ROOT)
    output = tmp_path / "answers"
    result = asyncio.run(
        run(configuration, output, provider=Provider(), counter=GPTOSSTokenCounter())
    )
    assert result["state"] == "completed_schedule"
    assert result["backend"] == "injected_test" and result["milestone_gate"] == "open"
    manifest, records = read(output / "manifest.json"), read(output / "records.json")
    assert manifest["provider_calls"] <= 80 and manifest["test_pacing_disabled"]
    assert len(records) == 83
    assert sum(r["status"] == "unsupported" for r in records) == 3
    assert not any(r["status"] in {"unrun", "failed", "cancelled"} for r in records)
    requests = [r for r in records if r["suite"] == "requests" and r["answer"]]
    affirmative = [r for r in requests if not r["answer"]["answer"]["abstained"]]
    assert affirmative
    for row in affirmative:
        assert row["trace_available"] and row["audit_error_code"] is None
        assert row["citation_resolution"] == 1
        assert row["ranked_evidence"] and row["supplied_evidence"]
        assert all(
            e["commit"] == "0e322af87745eff34caffe4df68456ebc20d9068" for e in row["cited_evidence"]
        )
        assert all(e["quote"] in e["original_enclosing_quote"] for e in row["cited_evidence"])
        trace_text = "".join(p.read_text() for p in (output / "traces").glob("*.json"))
        assert row["provider_requests"][0]["input"]["question"] not in trace_text
    conflict = next(r for r in records if r["case_id"] == "diagnostic-conflict")
    assert conflict["answer"]["answer"]["abstained"]
    assert conflict["answer"]["answer"]["reason"] == "conflicting_evidence"
    assert conflict["provider_requests"] == []
    report = read(output / "report.json")
    assert not report["live_run_complete"]
    assert report["suites"]["requests"]["metrics"]["task_correctness"]["mean"] is None
    assert report["suites"]["controlled_diagnostics"]["human_reviewed"] == 0
