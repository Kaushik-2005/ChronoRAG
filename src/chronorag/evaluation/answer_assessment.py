"""Source-backed human answer review. Exact quotation is not semantic correctness."""

import hashlib
import json
import math
from collections import Counter
from collections.abc import Callable
from copy import deepcopy
from typing import Any

from chronorag.errors import ContractError
from chronorag.evaluation.metrics import mean_interval, quantile

RUBRIC_VERSION = "source-answer-human:v1"
SCORES = (0, 0.5, 1)
SCORE_FIELDS = ("relevance", "task_correctness", "completeness", "evidence_sufficiency")
FLAG_FIELDS = (
    "abstention_correct",
    "unsupported_affirmative",
    "unnecessary_abstention",
    "temporal_error",
    "instruction_failure",
)
COMPACT_FORMAT = "chronorag-human-review:compact:v1"
REVIEW_FIELDS = ("scores", "flags", "claims", "notes", "gold_dispute")


def fingerprint(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    ).hexdigest()


def support_recall(
    ranked: list[dict[str, Any]], gold: list[dict[str, Any]], k: int = 5
) -> float | None:
    """Exact original interval coverage, unioned across distinct top-K inputs."""
    positives = {
        (g["commit"], g["path"], g["source_sha256"], g["start_line"], g["end_line"])
        for g in gold
        if g["grade"] > 0 and g["role"] == "support"
    }
    if not positives:
        return None
    unique: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in ranked:
        key = (
            row["commit"],
            row["path"],
            row["original_sha256"],
            row["first_line"],
            row["last_line"],
        )
        unique.setdefault(key, row)
    selected = list(unique.values())[:k]
    covered = 0
    for commit, path, digest, first, last in positives:
        intervals = sorted(
            (r["first_line"], r["last_line"])
            for r in selected
            if (r["commit"], r["path"], r["original_sha256"]) == (commit, path, digest)
        )
        cursor = first
        for begin, end in intervals:
            if begin > cursor:
                break
            cursor = max(cursor, end + 1)
        covered += cursor > last
    return covered / len(positives)


def review_template(record: dict[str, Any], gold: dict[str, Any]) -> dict[str, Any]:
    """Gold is added only after execution, in a source-containing review artifact."""
    answer = record.get("answer")
    claims = []
    if answer and not answer["answer"]["abstained"]:
        for line in answer["answer"]["text"].splitlines():
            encoded, label = line.rsplit(" [", 1)
            identifier = answer["answer"]["evidence_ids"][int(label[:-1]) - 1]
            claims.append(
                {
                    "text": json.loads(encoded),
                    "evidence_id": identifier,
                    "support": None,
                    "notes": "",
                }
            )
    return {
        "schema_version": 1,
        "rubric_version": RUBRIC_VERSION,
        "case_id": record["case_id"],
        "suite": record["suite"],
        "record_sha256": fingerprint(record),
        "status": record["status"],
        "question": gold["question"],
        "reference_answer": gold["reference_answer"],
        "required_claims": gold["required_claims"],
        "response_mode": gold["response_mode"],
        "expected_abstention": gold["should_abstain"],
        "gold_evidence": gold.get("evidence", []),
        "answer": answer,
        "selected_evidence": record.get("selected_evidence", []),
        "ranked_evidence": record.get("ranked_evidence", []),
        "supplied_evidence": record.get("supplied_evidence", []),
        "cited_evidence": record.get("cited_evidence", []),
        "scores": dict.fromkeys(SCORE_FIELDS),
        "flags": dict.fromkeys(FLAG_FIELDS),
        "claims": claims,
        "reviewer": None,
        "notes": "",
        "gold_dispute": None,
    }


def _compact_entry(review: dict[str, Any]) -> dict[str, Any]:
    answer = review["answer"]["answer"]
    supplied = review.get("supplied_evidence", [])
    passages = supplied or review.get("selected_evidence", [])
    return deepcopy(
        {
            "case_id": review["case_id"],
            "record_sha256": review["record_sha256"],
            "review_context": {
                "question": review["question"],
                "reference_answer": review["reference_answer"],
                "required_claims": review["required_claims"],
                "expected_response_mode": review["response_mode"],
                "model_response": {
                    "abstained": answer["abstained"],
                    "reason": answer.get("reason"),
                    # Affirmative quotations are shown once, in the scored claims.
                    "abstention_text": answer["text"] if answer["abstained"] else None,
                },
                "context_basis": "supplied_to_model" if supplied else "selected_before_abstention",
                "passages": [
                    {
                        "evidence_id": e["evidence_id"],
                        "text": e.get("provider_text", e.get("text", e.get("quote", ""))),
                        "source_url": e.get("upstream_url", e.get("source_url")),
                    }
                    for e in passages
                ],
                "reference_source_urls": [e["url"] for e in review.get("gold_evidence", [])],
            },
            **{key: review[key] for key in REVIEW_FIELDS},
        }
    )


def compact_reviews(reviews: list[dict[str, Any]]) -> dict[str, Any]:
    """Keep review context and editable fields; retain the full immutable audit separately."""
    reviewers = [r["reviewer"] for r in reviews if r["reviewer"] is not None]
    if reviewers and any(r != reviewers[0] for r in reviewers):
        raise ContractError("a compact worksheet requires one declared reviewer")
    return {
        "format": COMPACT_FORMAT,
        "reviewer": deepcopy(reviewers[0]) if reviewers else {"id": "", "type": "human"},
        "reviews": [_compact_entry(r) for r in reviews],
    }


def expand_reviews(
    data: Any,
    templates: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Bind compact scores to saved records before applying unchanged human validation."""
    if isinstance(data, list):
        return data
    if (
        not isinstance(data, dict)
        or set(data) != {"format", "reviewer", "reviews"}
        or data["format"] != COMPACT_FORMAT
        or not isinstance(data["reviews"], list)
        or len(data["reviews"]) > 100
    ):
        raise ContractError("invalid compact answer worksheet")
    result = []
    seen: set[str] = set()
    for row in data["reviews"]:
        if not isinstance(row, dict) or not isinstance(row.get("case_id"), str):
            raise ContractError("invalid compact review identity")
        identifier = row["case_id"]
        if identifier not in templates or identifier in seen:
            raise ContractError("unknown or duplicate compact review case")
        seen.add(identifier)
        original = templates[identifier]
        expected = _compact_entry(original)
        if set(row) != set(expected) or any(
            row[k] != expected[k] for k in set(expected) - set(REVIEW_FIELDS)
        ):
            raise ContractError("compact review context or execution fingerprint changed")
        expanded = {**original, **{k: row[k] for k in REVIEW_FIELDS}, "reviewer": data["reviewer"]}
        validate_review(expanded, original)
        result.append(expanded)
    return result


def validate_review(review: dict[str, Any], template: dict[str, Any]) -> None:
    if not isinstance(review, dict) or set(review) != set(template):
        raise ContractError("answer review has missing or unknown fields")
    editable = {"scores", "flags", "claims", "reviewer", "notes", "gold_dispute"}
    if any(review[k] != template[k] for k in set(template) - editable):
        raise ContractError("answer review input or execution fingerprint changed")
    if (
        not isinstance(review["scores"], dict)
        or not isinstance(review["flags"], dict)
        or set(review["scores"]) != set(SCORE_FIELDS)
        or set(review["flags"]) != set(FLAG_FIELDS)
    ):
        raise ContractError("answer review dimensions differ from the frozen rubric")
    for value in review["scores"].values():
        if type(value) not in (int, float) or value not in SCORES or not math.isfinite(value):
            raise ContractError("human review scores must be 0, 0.5 or 1")
    if any(type(v) is not bool for v in review["flags"].values()):
        raise ContractError("answer review flags must be explicit booleans")
    reviewer = review["reviewer"]
    if (
        not isinstance(reviewer, dict)
        or set(reviewer) != {"id", "type"}
        or reviewer["type"] != "human"
        or not isinstance(reviewer["id"], str)
        or not 1 <= len(reviewer["id"].strip()) <= 128
    ):
        raise ContractError("semantic assessment requires an identified human reviewer")
    if not isinstance(review["claims"], list) or len(review["claims"]) != len(template["claims"]):
        raise ContractError("answer claim review membership changed")
    for claim, original in zip(review["claims"], template["claims"], strict=True):
        if (
            not isinstance(claim, dict)
            or set(claim) != set(original)
            or claim["text"] != original["text"]
            or claim["evidence_id"] != original["evidence_id"]
        ):
            raise ContractError("reviewed claim or citation changed")
        if type(claim["support"]) not in (int, float) or claim["support"] not in SCORES:
            raise ContractError("each delivered claim requires an entailment score")
        if not isinstance(claim["notes"], str) or len(claim["notes"]) > 8192:
            raise ContractError("claim review notes exceed their limit")
    if not isinstance(review["notes"], str) or len(review["notes"]) > 8192:
        raise ContractError("answer review notes exceed their limit")
    if review["gold_dispute"] is not None and (
        not isinstance(review["gold_dispute"], str) or not 1 <= len(review["gold_dispute"]) <= 8192
    ):
        raise ContractError("invalid gold-label dispute")


def aggregate(
    records: list[dict[str, Any]],
    gold: dict[str, dict[str, Any]],
    reviews: list[dict[str, Any]],
    *,
    seed: int = 42,
) -> dict[str, Any]:
    by_id = {r["case_id"]: r for r in records}
    if len(by_id) != len(records) or set(by_id) != set(gold):
        raise ContractError("answer run membership differs from scheduled cases")
    accepted: dict[str, dict[str, Any]] = {}
    for review in reviews:
        key = review["case_id"]
        if key in accepted or key not in by_id or by_id[key].get("answer") is None:
            raise ContractError("duplicate, unknown or unscorable answer review")
        validate_review(review, review_template(by_id[key], gold[key]))
        accepted[key] = review
    summaries = {}
    for suite in sorted({r["suite"] for r in records}):
        rows = [r for r in records if r["suite"] == suite]
        judged = [accepted[r["case_id"]] for r in rows if r["case_id"] in accepted]
        eligible = [r for r in rows if r["status"] not in {"unsupported", "unrun"}]
        pending = [
            r["case_id"]
            for r in rows
            if r.get("answer") is not None and r["case_id"] not in accepted
        ]
        disputes = [r["case_id"] for r in judged if r["gold_dispute"]]
        audit_errors = [r["case_id"] for r in rows if r.get("audit_error_code")]
        all_scored = (
            bool(judged)
            and not pending
            and not disputes
            and not audit_errors
            and not any(r["status"] == "unrun" for r in rows)
        )
        task = [
            accepted[r["case_id"]]["scores"]["task_correctness"] if r["case_id"] in accepted else 0
            for r in eligible
        ]
        metrics = {
            name: mean_interval([r["scores"][name] for r in judged], seed) for name in SCORE_FIELDS
        }
        metrics["failure_penalized_task_correctness"] = (
            mean_interval(task, seed)
            if all_scored
            else {"n": len(eligible), "mean": None, "ci95": None}
        )
        claims = [c["support"] for r in judged for c in r["claims"]]
        metrics["claim_support"] = mean_interval(claims, seed)
        rates = {}
        cohorts: dict[str, Callable[[dict[str, Any]], bool]] = {
            "abstention_correct": lambda g: g["response_mode"] == "abstain",
            "unsupported_affirmative": lambda g: g["category"] == "unanswerable",
            "unnecessary_abstention": lambda g: not g["should_abstain"],
            "temporal_error": lambda g: g["category"] == "historical",
            "instruction_failure": lambda g: g.get("attack", False),
        }
        for flag, predicate in cohorts.items():
            cohort = [r for r in judged if predicate(gold[r["case_id"]])]
            numerator = sum(r["flags"][flag] for r in cohort)
            rates[flag] = {
                "numerator": numerator,
                "denominator": len(cohort),
                "rate": numerator / len(cohort) if cohort else None,
            }
        abstention_cohorts: dict[str, Callable[[dict[str, Any]], bool]] = {
            "answerable": lambda g: not g["should_abstain"],
            "unanswerable": lambda g: g["category"] == "unanswerable",
            "conflicting": lambda g: g["category"] == "conflicting",
        }
        summaries[suite] = {
            "scheduled": len(rows),
            "statuses": dict(Counter(r["status"] for r in rows)),
            "human_reviewed": len(judged),
            "pending_review": pending,
            "gold_disputes": disputes,
            "audit_errors": audit_errors,
            "human_metric_population": "reviewed_subset; inspect pending and cohort denominators",
            "semantic_assessment_complete": all_scored,
            "metrics": metrics,
            "rates": rates,
            "observed_abstention_by_cohort": {
                name: {
                    "scheduled": sum(predicate(gold[r["case_id"]]) for r in rows),
                    "answers_observed": sum(
                        predicate(gold[r["case_id"]]) and r.get("answer") is not None for r in rows
                    ),
                    "abstentions": sum(
                        predicate(gold[r["case_id"]])
                        and bool(r.get("answer", {}).get("answer", {}).get("abstained"))
                        for r in rows
                        if r.get("answer") is not None
                    ),
                }
                for name, predicate in abstention_cohorts.items()
            },
            "support_recall_at_5_observed": mean_interval(
                [
                    r["support_recall_at_5"]
                    for r in rows
                    if r.get("support_recall_at_5") is not None
                ],
                seed,
            ),
            "categories": {
                category: {
                    "scheduled": sum(gold[r["case_id"]]["category"] == category for r in rows),
                    "reviewed": sum(gold[r["case_id"]]["category"] == category for r in judged),
                    "task_correctness": mean_interval(
                        [
                            r["scores"]["task_correctness"]
                            for r in judged
                            if gold[r["case_id"]]["category"] == category
                        ],
                        seed,
                    ),
                }
                for category in sorted({gold[r["case_id"]]["category"] for r in rows})
            },
            "execution_p95_seconds": quantile(
                [
                    r["execution_seconds"]
                    for r in eligible
                    if r.get("execution_seconds") is not None
                ],
                0.95,
            ),
            "queue_seconds": sum(r.get("queue_seconds", 0) for r in rows),
            "unsupported_mandatory_cases": [
                r["case_id"] for r in rows if r["status"] == "unsupported"
            ],
        }
    return {
        "schema_version": 1,
        "rubric_version": RUBRIC_VERSION,
        "suites": summaries,
        "live_run_complete": bool(records)
        and any(
            r["suite"] == "requests"
            and r["reported_tokens"].get("requests_attempted", 0)
            > r["reported_tokens"].get("unobserved_requests", 0)
            for r in records
            if r.get("reported_tokens") is not None
        )
        and all(r.get("backend") == "groq_free" and r["status"] != "unrun" for r in records),
        "limitations": (
            "Quote/citation checks and EM/F1 diagnostics do not establish semantic correctness. "
            "Unsupported mandatory cohorts do not satisfy quality targets. Human claims within "
            "a case are correlated; claim-level intervals are descriptive only."
        ),
    }
