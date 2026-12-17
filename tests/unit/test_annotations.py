"""Offline source-label integrity and held-out access boundaries."""

import copy
import hashlib
import json
from pathlib import Path

import pytest

from chronorag.errors import ChronoRAGError, ContractError
from chronorag.evaluation.annotations import load_split, main, validate_partition, validate_rows

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / "experiments/configs/requests-annotations-v1.json"


@pytest.fixture
def annotation():
    # Only development labels are available to routine tests.
    _, rows = load_split(PROTOCOL, ROOT)
    scope = json.loads((ROOT / "experiments/configs/requests-scope-v1.json").read_bytes())
    return copy.deepcopy(rows[0]), scope


def test_committed_development_labels_and_declared_partition():
    protocol, rows = load_split(PROTOCOL, ROOT)
    assert len(rows) == 79
    assert sum(part["count"] for part in protocol["splits"].values()) == 120
    assert not set(protocol["splits"]["dev"]["ids"]) & set(protocol["splits"]["test"]["ids"])
    families = protocol["families"]
    assert len({f["id"] for f in families}) == len(families)
    for split in ("dev", "test"):
        assert (
            sum(f["count"] for f in families if f["split"] == split)
            == protocol["splits"][split]["count"]
        )
    assert len(set(protocol["review"]["sample_ids"])) >= 24
    assert protocol["coverage"]["genuine_contradictions"] == 0


def test_independent_review_record_and_final_partition():
    protocol, rows = load_split(PROTOCOL, ROOT)
    review = protocol["review"]
    path = ROOT / review["public_record"]
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == review["public_record_sha256"]
    record = json.loads(raw)
    assert record["reviewer"]["type"] == "agent"
    assert record["reviewer"]["human_review"] is False
    assert review["independent_reviewer"] != review["author"]
    assert record["reviewed_count"] == len(set(record["reviewed_ids"])) == 29
    assert record["reviewed_count"] / 120 >= review["minimum_fraction"]
    assert record["not_individually_reviewed"] == 91
    assert record["original_verdict_counts"] == {"accept": 23, "change": 6}
    assert record["final_recheck"] == "accepted" and record["unresolved"] == 0
    assert record["scores_observed"] is False
    assert protocol["freeze"]["stage"] == "frozen"
    acceptance = {key: protocol[key] for key in record["acceptance_configuration_fields"]}
    acceptance_hash = hashlib.sha256(
        json.dumps(acceptance, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    assert acceptance_hash == record["acceptance_configuration_sha256"]
    assert acceptance_hash == protocol["freeze"]["acceptance_configuration_sha256"]
    semantic = copy.deepcopy(rows)
    for row in semantic:
        del row["annotation"]["independent_review"]
    assert (
        hashlib.sha256(
            json.dumps(semantic, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        == record["semantic_sha256"]["dev"]
    )
    for split in ("dev", "test"):
        assert record["current_split_sha256"][split] == protocol["splits"][split]["sha256"]
    sampled = set(record["reviewed_ids"])
    for row in rows:
        expected = "accepted" if row["id"] in sampled else "not_sampled"
        assert row["annotation"]["independent_review"] == expected
    moved = "requests-send-and-error-flow-01"
    assert moved not in protocol["splits"]["dev"]["ids"]
    assert moved in protocol["splits"]["test"]["ids"]


@pytest.mark.parametrize("ci,opt_in", [(None, False), ("true", True), ("1", True)])
def test_heldout_refused_before_opening_files(monkeypatch, ci, opt_in, tmp_path):
    if ci is None:
        monkeypatch.delenv("CI", raising=False)
    else:
        monkeypatch.setenv("CI", ci)
    with pytest.raises(ChronoRAGError, match="held-out labels"):
        load_split(tmp_path / "missing.json", tmp_path, "test", allow_heldout=opt_in)


def test_cli_failure_stays_off_stdout(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["annotations", "--split", "test"])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert json.loads(captured.err)["code"] == "unsupported"


@pytest.mark.parametrize(
    "change",
    ["source-hash", "url", "span", "grade", "abstention", "cutoff", "unknown", "duplicate"],
)
def test_invalid_source_annotation_rejected(annotation, change):
    row, scope = annotation
    if change == "source-hash":
        row["evidence"][0]["source_sha256"] = "0" * 64
    elif change == "url":
        row["evidence"][0]["url"] = "https://example.com/unpinned"
    elif change == "span":
        row["evidence"][0]["start_line"] = 0
    elif change == "grade":
        row["evidence"][0]["grade"] = 0
    elif change == "abstention":
        row["should_abstain"] = True
    elif change == "cutoff":
        row["temporal"]["as_of"] = "2024-05-30T00:00:00"
    elif change == "unknown":
        row["private_note"] = "not in the public schema"
    rows = [row, copy.deepcopy(row)] if change == "duplicate" else [row]
    with pytest.raises(ContractError):
        validate_rows(rows, scope, "dev")


def test_scope_context_is_not_positive_gold(annotation):
    row, scope = annotation
    row["response_mode"], row["should_abstain"] = "abstain", True
    for item in row["evidence"]:
        item["role"], item["grade"] = "scope_context", 0
    validate_rows([row], scope, "dev")
    row["evidence"][0]["grade"] = 2
    with pytest.raises(ContractError, match="positive relevance"):
        validate_rows([row], scope, "dev")


def test_retained_source_and_span_hashes(annotation, tmp_path):
    row, scope = annotation
    evidence = row["evidence"][0]
    row["evidence"] = [evidence]
    raw = b"first\nsecond\n"
    digest = hashlib.sha256(raw).hexdigest()
    evidence.update(start_line=1, end_line=2, source_sha256=digest, span_sha256=digest)
    evidence["url"] = (
        f"https://github.com/psf/requests/blob/{evidence['commit']}/{evidence['path']}#L1-L2"
    )
    source = next(
        f
        for s in scope["snapshots"]
        if s["commit"] == evidence["commit"]
        for f in s["files"]
        if f["path"] == evidence["path"]
    )
    source["sha256"] = digest
    target = tmp_path / evidence["commit"] / evidence["path"]
    target.parent.mkdir(parents=True)
    target.write_bytes(raw)
    validate_rows([row], scope, "dev", tmp_path)
    evidence["span_sha256"] = "0" * 64
    with pytest.raises(ContractError, match="span does not resolve"):
        validate_rows([row], scope, "dev", tmp_path)
    target.write_bytes(raw + b"changed\n")
    with pytest.raises(ContractError, match="source fingerprint"):
        validate_rows([row], scope, "dev", tmp_path)


@pytest.mark.parametrize("leak", ["id", "family", "question"])
def test_cross_split_leakage(annotation, leak):
    row, _ = annotation
    other = copy.deepcopy(row)
    other.update(id="different-id", family="different-family", question="Different question")
    other[leak] = row[leak]
    if leak == "question":
        other[leak] = row[leak].upper() + "!"
    with pytest.raises(ContractError, match="leak"):
        validate_partition([row], [other])


@pytest.mark.parametrize("change", ["scope", "split", "duplicate-key", "path"])
def test_manifest_drift_and_workspace_escape(tmp_path, change):
    protocol = json.loads(PROTOCOL.read_bytes())
    protocol["scope_path"] = "scope.json"
    scope = (ROOT / "experiments/configs/requests-scope-v1.json").read_bytes()
    (tmp_path / "scope.json").write_bytes(scope)
    protocol["splits"]["dev"]["path"] = "dev.jsonl"
    raw = (ROOT / "experiments/fixtures/requests-tls-v1.dev.jsonl").read_bytes()
    if change == "scope":
        (tmp_path / "scope.json").write_bytes(b"{}")
    elif change == "split":
        raw += b"\n"
    elif change == "duplicate-key":
        raw = b'{"id":"one","id":"two"}\n'
        protocol["splits"]["dev"]["sha256"] = hashlib.sha256(raw).hexdigest()
    else:
        protocol["splits"]["dev"]["path"] = "../outside.jsonl"
    (tmp_path / "dev.jsonl").write_bytes(raw)
    path = tmp_path / "protocol.json"
    path.write_text(json.dumps(protocol), encoding="utf-8")
    with pytest.raises(ContractError):
        load_split(path, tmp_path)
