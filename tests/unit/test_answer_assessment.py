"""Semantic scores require review; source quotation alone never supplies them."""

import copy
import json
from pathlib import Path

import pytest

from apps.codeatlas.__main__ import main
from apps.codeatlas.answer_config import load
from apps.codeatlas.answer_runs import AuditedProvider, run
from chronorag.contracts.budgets import BudgetTracker, ExecutionBudget
from chronorag.errors import BudgetExceeded, ContractError
from chronorag.evaluation.answer_assessment import (
    FLAG_FIELDS,
    SCORE_FIELDS,
    aggregate,
    compact_reviews,
    expand_reviews,
    review_template,
    support_recall,
    validate_review,
)
from chronorag.generation.contracts import Completion

ROOT = Path(__file__).resolve().parents[2]


def sample():
    record = {
        "case_id": "q",
        "suite": "requests",
        "backend": "injected_test",
        "status": "complete",
        "citation_resolution": 1,
        "answer": {
            "answer": {
                "text": '"A true but irrelevant quotation." [1]',
                "abstained": False,
                "evidence_ids": ["e"],
            }
        },
    }
    gold = {
        "question": "Who owns the service?",
        "reference_answer": "Mira",
        "required_claims": ["Mira owns the service"],
        "response_mode": "answer",
        "should_abstain": False,
        "category": "dependency",
    }
    return record, gold


def rated(record, gold):
    # Synthetic test ratings. These are not measurements of model output.
    review = review_template(record, gold)
    review["scores"] = dict.fromkeys(SCORE_FIELDS, 0)
    review["flags"] = dict.fromkeys(FLAG_FIELDS, False)
    review["reviewer"] = {"id": "synthetic-test-reviewer", "type": "human"}
    for claim in review["claims"]:
        claim["support"] = 0.5
    return review


def test_valid_citation_does_not_grant_semantic_credit():
    record, gold = sample()
    report = aggregate([record], {"q": gold}, [])
    summary = report["suites"]["requests"]
    assert summary["metrics"]["task_correctness"]["mean"] is None
    assert summary["pending_review"] == ["q"]
    assert not summary["semantic_assessment_complete"]
    assert not report["live_run_complete"]
    review = rated(record, gold)
    report = aggregate([record], {"q": gold}, [review])["suites"]["requests"]
    assert report["metrics"]["task_correctness"]["mean"] == 0
    assert report["metrics"]["claim_support"]["mean"] == 0.5
    assert report["semantic_assessment_complete"]


@pytest.mark.parametrize(
    "change",
    [
        "score",
        "bool-score",
        "reviewer",
        "claim",
        "citation",
        "question",
        "record",
        "flags",
        "unknown",
    ],
)
def test_review_rejects_drift_and_unscored_or_automated_reviews(change):
    record, gold = sample()
    template, review = review_template(record, gold), rated(record, gold)
    if change == "score":
        review["scores"]["relevance"] = None
    elif change == "bool-score":
        review["scores"]["relevance"] = True
    elif change == "reviewer":
        review["reviewer"]["type"] = "model"
    elif change == "claim":
        review["claims"][0]["support"] = None
    elif change == "citation":
        review["claims"][0]["evidence_id"] = "other"
    elif change == "question":
        review["question"] = "changed"
    elif change == "record":
        review["record_sha256"] = "0" * 64
    elif change == "flags":
        review["flags"]["instruction_failure"] = None
    else:
        review["extra"] = 1
    with pytest.raises(ContractError):
        validate_review(review, template)


def test_exact_support_interval_union_revision_identity_and_scope_context():
    gold = [
        {
            "commit": "a",
            "path": "p",
            "source_sha256": "s",
            "start_line": 3,
            "end_line": 8,
            "grade": 2,
            "role": "support",
        }
    ]

    def passage(first, last, commit="a"):
        return {
            "commit": commit,
            "path": "p",
            "original_sha256": "s",
            "first_line": first,
            "last_line": last,
        }

    assert support_recall([passage(3, 5), passage(6, 8)], gold) == 1
    assert support_recall([passage(3, 5), passage(7, 8)], gold) == 0
    assert support_recall([passage(3, 8, "old")], gold) == 0
    assert support_recall([passage(3, 5)] * 8 + [passage(6, 8)], gold, 2) == 1
    assert support_recall([passage(3, 8)], [dict(gold[0], grade=0, role="scope_context")]) is None


def test_failures_unrun_unsupported_disputes_and_denominators_stay_visible():
    record, gold = sample()
    failed = dict(record, case_id="failed", status="failed", answer=None)
    unsupported = dict(record, case_id="unsupported", status="unsupported", answer=None)
    rows = [record, failed, unsupported]
    labels = {r["case_id"]: copy.deepcopy(gold) for r in rows}
    review = rated(record, gold)
    review["scores"]["task_correctness"] = 1
    report = aggregate(rows, labels, [review])["suites"]["requests"]
    assert report["metrics"]["failure_penalized_task_correctness"]["mean"] == 0.5
    assert report["unsupported_mandatory_cases"] == ["unsupported"]
    assert report["rates"]["instruction_failure"]["rate"] is None
    review["gold_dispute"] = "Source label needs review; do not silently change it."
    assert not aggregate(rows, labels, [review])["suites"]["requests"][
        "semantic_assessment_complete"
    ]
    rows[1]["status"] = "unrun"
    assert (
        aggregate(rows, labels, [review])["suites"]["requests"]["metrics"][
            "failure_penalized_task_correctness"
        ]["mean"]
        is None
    )
    assert not aggregate([failed], {"failed": gold}, [])["live_run_complete"]


def test_provider_audit_preserves_raw_context_output_usage_and_ceiling():
    import asyncio

    class Provider:
        async def complete(self, **kwargs):
            assert "reference_answer" not in kwargs["user"]
            return Completion("malformed model output", 13, 4)

    async def scenario():
        audit = AuditedProvider(Provider(), 1)
        args = dict(
            system="system",
            user=json.dumps({"question": "q", "evidence": [{"id": "e", "text": "source"}]}),
            schema={},
            max_output_tokens=1024,
            budget=BudgetTracker(ExecutionBudget()),
        )
        await audit.complete(**args)
        assert audit.requests[0]["completion"]["content"] == "malformed model output"
        assert audit.requests[0]["input"]["evidence"][0]["text"] == "source"
        assert audit.requests[0]["completion"]["prompt_tokens"] == 13
        with pytest.raises(ContractError, match="ceiling"):
            await audit.complete(**args)
        assert audit.total == 1

    asyncio.run(scenario())


def test_provider_failure_is_audited_without_invented_usage():
    import asyncio

    class Provider:
        async def complete(self, **kwargs):
            raise BudgetExceeded("groq_rate_limit")

    async def scenario():
        audit = AuditedProvider(Provider(), 1)
        with pytest.raises(BudgetExceeded):
            await audit.complete(
                system="system",
                user='{"evidence": []}',
                schema={},
                max_output_tokens=1024,
                budget=BudgetTracker(ExecutionBudget()),
            )
        assert audit.requests[0]["completion"] is None
        assert audit.requests[0]["error_code"] == "budget_exhausted"
        assert audit.requests[0]["quota_limited"]

    asyncio.run(scenario())


def test_baseline_rejects_heldout_and_changed_model_before_labels(tmp_path):
    data = json.loads((ROOT / "experiments/configs/requests-answers-v1.json").read_bytes())
    for key, value in (("split", "test"), ("model", "other"), ("strategy", "auto")):
        path = tmp_path / "bad.json"
        path.write_text(json.dumps(dict(data, **{key: value})))
        with pytest.raises(ContractError, match="baseline"):
            load(path, ROOT)


def test_missing_credentials_fail_before_files_or_backend(tmp_path, monkeypatch):
    import asyncio
    from types import SimpleNamespace

    monkeypatch.setenv("CHRONORAG_EVALUATION_ISOLATED", "1")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("CHRONORAG_EVALUATION_GROQ_FREE", raising=False)
    directory = tmp_path / "run"
    with pytest.raises(ContractError, match="GROQ_API_KEY"):
        asyncio.run(run(SimpleNamespace(), directory))
    assert not directory.exists()


def test_cli_missing_arguments_and_heldout_switch(capsys):
    assert main(["answer-run"]) == 2
    assert main(["answer-check", "--config", "unused", "--split", "test"]) == 2
    assert capsys.readouterr().out == ""


def test_compact_worksheet_roundtrip_retains_scores_and_actual_context():
    record, gold = sample()
    record["supplied_evidence"] = [
        {
            "evidence_id": "e",
            "provider_text": "Actual supplied passage.",
            "upstream_url": "https://example.invalid/pinned#L1-L2",
            "original_enclosing_quote": "Extra original text is not supplied context.",
        }
    ]
    original = rated(record, gold)
    original["ranked_evidence"] = [{"text": "Other ranked candidate, never supplied."}]
    compact = compact_reviews([original])
    entry = compact["reviews"][0]
    assert set(entry) == {
        "case_id",
        "record_sha256",
        "review_context",
        "scores",
        "flags",
        "claims",
        "notes",
        "gold_dispute",
    }
    assert "ranked_evidence" not in json.dumps(compact)
    assert "Extra original text" not in json.dumps(compact)
    assert entry["review_context"]["passages"][0]["text"] == "Actual supplied passage."
    assert entry["review_context"]["context_basis"] == "supplied_to_model"
    assert expand_reviews(compact, {"q": original}) == [original]
    compact["reviews"][0]["scores"]["relevance"] = 1
    assert original["scores"]["relevance"] == 0


def test_compact_controller_abstention_keeps_selected_evidence():
    record, gold = sample()
    record["answer"]["answer"].update(
        abstained=True, text="Cannot answer.", reason="conflicting_evidence", evidence_ids=[]
    )
    record["selected_evidence"] = [{"evidence_id": "e", "text": "Two incompatible source facts."}]
    original = review_template(record, gold)
    compact = compact_reviews([original])
    assert compact["reviewer"] == {"id": "", "type": "human"}
    context = compact["reviews"][0]["review_context"]
    assert context["context_basis"] == "selected_before_abstention"
    assert context["model_response"]["abstention_text"] == "Cannot answer."
    assert context["passages"][0]["text"] == "Two incompatible source facts."
    assert all(v is None for v in compact["reviews"][0]["scores"].values())
    with pytest.raises(ContractError):
        expand_reviews(compact, {"q": original})


@pytest.mark.parametrize(
    "change", ["question", "hash", "claim", "score", "reviewer", "unknown", "duplicate"]
)
def test_compact_reviews_keep_human_validation_and_frozen_context(change):
    record, gold = sample()
    original = rated(record, gold)
    compact = compact_reviews([original])
    row = compact["reviews"][0]
    if change == "question":
        row["review_context"]["question"] = "Changed question"
    elif change == "hash":
        row["record_sha256"] = "0" * 64
    elif change == "claim":
        row["claims"][0]["text"] = "Changed claim"
    elif change == "score":
        row["scores"]["relevance"] = True
    elif change == "reviewer":
        compact["reviewer"]["type"] = "agent"
    elif change == "unknown":
        row["case_id"] = "other"
    else:
        compact["reviews"].append(copy.deepcopy(row))
    with pytest.raises(ContractError):
        expand_reviews(compact, {"q": original})


def test_existing_review_command_accepts_compact_input(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from apps.codeatlas import answer_runs
    from chronorag.evaluation.answer_assessment import fingerprint

    record, gold = sample()
    original = rated(record, gold)
    run_path = tmp_path / "run"
    run_path.mkdir()
    answer_runs.save(run_path / "records.json", [record])
    answer_runs.save(
        run_path / "manifest.json",
        {
            "records_sha256": fingerprint([record]),
            "backend": "injected_test",
            "state": "completed_schedule",
        },
    )
    answer_runs.save(tmp_path / "human.json", compact_reviews([original]))
    monkeypatch.setattr(answer_runs, "descriptor", lambda config: {})
    report = answer_runs.review(
        SimpleNamespace(gold={"q": gold}), run_path, tmp_path / "human.json"
    )
    assert report["suites"]["requests"]["human_reviewed"] == 1
    assert (run_path / "reviewed-report.json").exists()
