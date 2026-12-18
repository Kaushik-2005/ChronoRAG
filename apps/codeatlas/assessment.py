"""Extraction-only assessment against source-reviewed labels, never QA answers."""

import platform
from collections import Counter
from pathlib import Path
from typing import Any

from chronorag.errors import ContractError

from .analysis import VERSION
from .scope import ScopePlan, read_bytes, read_json, sha256, source_lines


def assess(plan: ScopePlan, labels: Path, *, expected_sha256: str | None = None) -> dict[str, Any]:
    raw = read_bytes(labels, 65536)
    if expected_sha256 is not None and sha256(raw) != expected_sha256:
        raise ContractError("extraction label fingerprint differs from its frozen protocol")
    gold = read_json(labels)
    if read_bytes(labels, 65536) != raw:
        raise ContractError("extraction labels changed while being read")
    if (
        gold.get("kind") != "codeatlas_extraction_labels"
        or gold.get("schema_version") != 1
        or gold.get("scope_sha256") != plan.scope_sha256
        or gold.get("scope_fingerprint_policy") != "canonical-json-v1"
        or gold.get("review_status") != "accepted"
        or not gold.get("reviewed_by")
    ):
        raise ContractError("extraction assessment requires accepted independent source labels")
    originals = {(o.commit, o.path): o for o in plan.originals if o.path.endswith(".py")}
    seen = set()
    rows = []
    total_tp = total_fp = total_fn = 0
    for file in gold["files"]:
        key = (file["commit"], file["path"])
        if key not in originals or key in seen:
            raise ContractError("extraction labels have duplicate or out-of-scope modules")
        seen.add(key)
        original = originals[key]
        if file["source_sha256"] != sha256(original.raw):
            raise ContractError("extraction gold source fingerprint differs")
        expected = set()
        for item in file["relations"]:
            if set(item) != {"subject", "predicate", "object", "origin", "first_line", "last_line"}:
                raise ContractError("invalid extraction gold fact fields")
            first, last = item["first_line"], item["last_line"]
            if (
                type(first) is not int
                or type(last) is not int
                or not 1 <= first <= last <= len(source_lines(original.raw.decode()))
            ):
                raise ContractError("invalid extraction gold source interval")
            if item["predicate"] not in {"IMPORTS", "DEFINES"} or item["origin"] not in {
                "static",
                "inferred",
            }:
                raise ContractError("unsupported extraction gold semantics")
            fact = (item["subject"], item["predicate"], item["object"], item["origin"], first, last)
            if fact in expected:
                raise ContractError("duplicate extraction gold fact")
            expected.add(fact)
        actual = {
            (
                o.relation.left,
                o.relation.predicate,
                o.relation.right,
                o.relation.origin,
                o.start_line,
                o.end_line,
            )
            for o in original.analysis.observations
        }
        tp, fp, fn = len(actual & expected), len(actual - expected), len(expected - actual)
        total_tp += tp
        total_fp += fp
        total_fn += fn
        rows.append(
            {
                "commit": key[0],
                "path": key[1],
                "true_positive": tp,
                "false_positive": fp,
                "false_negative": fn,
                "unexpected": sorted(actual - expected),
                "missing": sorted(expected - actual),
            }
        )
    if seen != set(originals):
        raise ContractError("extraction gold does not cover every selected Python module")
    precision = total_tp / (total_tp + total_fp) if total_tp + total_fp else None
    recall = total_tp / (total_tp + total_fn) if total_tp + total_fn else None
    return {
        "schema_version": 1,
        "kind": "codeatlas_extraction_assessment",
        "label_version": gold["version"],
        "labels_sha256": sha256(raw),
        "scope_sha256": plan.scope_sha256,
        "extraction_version": VERSION,
        "modules": len(rows),
        "true_positive": total_tp,
        "false_positive": total_fp,
        "false_negative": total_fn,
        "micro_precision": precision,
        "micro_recall": recall,
        "per_module": rows,
        "meets_targets": precision is not None
        and recall is not None
        and precision >= gold["targets"]["precision_min"]
        and recall >= gold["targets"]["recall_min"],
        "targets": gold["targets"],
        "diagnostic_counts": dict(
            Counter(n.code for o in plan.originals for n in o.analysis.notices)
        ),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.system(),
            "machine": platform.machine(),
        },
        "limitations": gold["limitations"]
        + [
            "Micro metrics cover only this supported static subset and exact labeled locations. "
            "No runtime causality, QA quality, retrieval quality or cross-repository "
            "generalization is measured."
        ],
    }
