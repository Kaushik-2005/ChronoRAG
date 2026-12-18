"""Exact original provenance, bounded static analysis and owned-run recovery."""

import asyncio
import copy
import hashlib
import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest

from apps.codeatlas.__main__ import main
from apps.codeatlas.analysis import analyze
from apps.codeatlas.application import question
from apps.codeatlas.assessment import assess
from apps.codeatlas.scope import prepare, selected_path, sha256, source_lines
from apps.codeatlas.scope_ingestion import budget, publish, resolve_citation
from chronorag.adapters.sqlite_sources import SQLiteSources
from chronorag.config import Settings
from chronorag.contracts.budgets import Usage
from chronorag.errors import ChronoRAGError, ContractError, ErrorCode


def fixture(tmp_path, snapshots):
    rows = []
    for index, files in enumerate(snapshots):
        commit = str(index + 1) * 40
        entries = []
        for path, raw in files.items():
            target = tmp_path / "sources" / commit / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw)
            entries.append(
                {
                    "path": path,
                    "bytes": len(raw),
                    "sha256": sha256(raw),
                    "git_blob_sha1": hashlib.sha1(
                        b"blob " + str(len(raw)).encode() + b"\0" + raw
                    ).hexdigest(),
                    "role": "candidate-retrieval-source",
                }
            )
        rows.append({"commit": commit, "files": entries})
    scope = {
        "status": "scope_approved",
        "repository": "https://github.com/example/synthetic",
        "repository_id": "synthetic-scope",
        "snapshots": rows,
    }
    (tmp_path / "scope.json").write_text(json.dumps(scope), encoding="utf-8")
    config = {
        "schema_version": 1,
        "scope_path": "scope.json",
        "scope_fingerprint_policy": "canonical-json-v1",
        "scope_sha256": sha256(json.dumps(scope, sort_keys=True, separators=(",", ":")).encode()),
        "sources_path": "sources",
        "revisions": [
            {"commit": s["commit"], "valid_from": f"2024-0{i + 1}-01T00:00:00Z"}
            for i, s in enumerate(rows)
        ],
    }
    path = tmp_path / "ingest.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


def plan_for(config):
    return prepare(config, len, lambda text: (text.strip(),))


def settings_for(tmp_path):
    return Settings(
        "scope-unit",
        tmp_path / "ledger.sqlite3",
        "bolt://127.0.0.1:17687",
        "synthetic",
        trace_dir=tmp_path / "traces",
    )


class Projection:
    """Test double; actual HydraDB compatibility requires the integration fixture."""

    def __init__(self):
        self.writes = {}
        self.removed = []
        self.fail_once = False
        self.block = False
        self.started = asyncio.Event()
        self.commits = []
        self.fail_at = None

    async def upsert(self, prepared, tracker):
        tracker.reserve(Usage(calls=1))
        self.commits.append(prepared.revision.upstream_revision)
        self.writes[prepared.revision.source_id] = prepared
        self.started.set()
        if self.block:
            await asyncio.Event().wait()
        if self.fail_once or len(self.commits) == self.fail_at:
            self.fail_once = False
            raise ChronoRAGError(ErrorCode.BACKEND_FAILURE, "synthetic lost acknowledgement")

    async def remove(self, collection, source, keep, tracker):
        tracker.reserve(Usage(calls=1))
        self.writes.pop(source, None)
        self.removed.append(source)


def test_package_imports_qualified_owners_and_diagnostics():
    path = "src/pkg/client.py"
    text = (
        "from .dep import value as renamed\nimport external\nimport importlib\n"
        "class Client:\n def send(self):\n  def nested(): pass\n"
        "  importlib.import_module('runtime')\n"
    )
    result = analyze(path, text, {path, "src/pkg/dep.py"})
    facts = {(o.relation.left, o.relation.predicate, o.relation.right) for o in result.observations}
    assert (path, "IMPORTS", "src/pkg/dep.py") in facts
    assert (path + ":Client", "DEFINES", path + ":Client.send") in facts
    assert not any("nested" in right for _, _, right in facts)
    assert {n.code for n in result.notices} >= {
        "unselected_import",
        "dynamic_import_unresolved",
        "nested_definition_unresolved",
    }
    assert not any(predicate == "CALLS" for _, predicate, _ in facts)


def test_from_import_candidate_and_ambiguous_module_are_explicit():
    path = "src/pkg/client.py"
    candidate = analyze(path, "from . import dep\n", {path, "src/pkg/dep.py"})
    assert candidate.observations[0].relation.origin == "inferred"
    assert candidate.notices[0].code == "from_import_submodule_candidate"
    ambiguous = analyze(path, "import pkg.dep\n", {path, "src/pkg/dep.py", "pkg/dep.py"})
    assert not ambiguous.observations
    assert ambiguous.notices[0].code == "ambiguous_selected_module"
    escaped = analyze(path, "from ...bad import x\n", {path})
    assert escaped.notices[0].code == "relative_import_outside_package"


def test_exact_byte_line_and_normalized_coordinates(tmp_path):
    raw = (
        "# e\u0301 \u2028 stays on this line\r\n" + "# padding\r\n" * 35 + "def chosen(): pass\r\n"
    ).encode()
    config = fixture(tmp_path, [{"pkg/source.py": raw}])
    plan = plan_for(config)
    assert len(plan.passages) > 1
    assert b"".join(p.raw for p in plan.passages) == raw
    assert len(source_lines(raw.decode())) == 37
    for p in plan.passages:
        assert raw[p.start_byte : p.end_byte] == p.raw
        assert raw.decode()[p.start_char : p.end_char].encode() == p.raw
    observed = [o for p in plan.passages for o in p.observations]
    assert observed[0].start_line == 37


def test_import_observation_is_not_split_between_inputs(tmp_path):
    raw = ("# padding\n" * 20 + "from .dep import (\n value,\n other,\n)\n").encode()
    config = fixture(tmp_path, [{"pkg/source.py": raw, "pkg/dep.py": b"value=1\nother=2\n"}])
    plan = plan_for(config)
    assert sum(len(p.observations) for p in plan.passages) == 1
    fact_passage = next(p for p in plan.passages if p.observations)
    assert b"from .dep import (" in fact_passage.raw and b")" in fact_passage.raw


@pytest.mark.parametrize(
    "bad",
    [b"\xff", b"x\x00y", b"x" * 65537, b"def broken(:\n"],
    ids=["invalid-utf8", "nul", "oversized", "syntax"],
)
def test_invalid_original_fails_before_any_publication(tmp_path, bad):
    config = fixture(tmp_path, [{"pkg/source.py": bad}])
    with pytest.raises(ContractError):
        plan_for(config)
    assert not (tmp_path / "ledger.sqlite3").exists()


def test_long_atomic_line_rejected_without_truncation(tmp_path):
    config = fixture(tmp_path, [{"source.txt": b"x" * 257}])
    with pytest.raises(ContractError, match="cannot fit"):
        plan_for(config)


def test_scope_and_original_drift_are_rejected(tmp_path):
    config = fixture(tmp_path, [{"source.txt": b"source\n"}])
    target = tmp_path / "sources" / ("1" * 40) / "source.txt"
    target.write_bytes(b"tamper\n")
    with pytest.raises(ContractError, match="fingerprint"):
        plan_for(config)
    (tmp_path / "scope.json").write_text("{}")
    with pytest.raises(ContractError, match="fingerprint"):
        plan_for(config)


def test_unknown_configuration_and_path_escape_rejected(tmp_path):
    config = fixture(tmp_path, [{"source.txt": b"source\n"}])
    data = json.loads(config.read_text())
    data["ignored_typo"] = True
    config.write_text(json.dumps(data))
    with pytest.raises(ContractError, match="configuration"):
        plan_for(config)
    for name in ("../private.txt", "C:/private.txt", "a/./b.txt", "/private.txt"):
        with pytest.raises(ContractError, match="path"):
            selected_path(tmp_path, "1" * 40, name)


def test_duplicate_updates_retirement_and_retained_citation(tmp_path):
    config = fixture(
        tmp_path,
        [
            {"old.py": b"def earlier(): pass\n", "same.py": b"def old(): pass\n"},
            {"new.py": b"def renamed(): pass\n", "same.py": b"def changed(): pass\n"},
        ],
    )
    plan, settings, backend = plan_for(config), settings_for(tmp_path), Projection()
    directory = tmp_path / "catalog"

    async def run():
        first = await publish(plan, settings, directory, projection=backend)
        ledger = SQLiteSources(settings.ledger)
        current = await ledger.current(settings.collection)
        assert len(current) == 2 and backend.removed
        historical = await ledger.snapshot(
            settings.collection, known_at=datetime.now(UTC), history=True
        )
        assert len(historical.revisions) == 4
        old = next(p.prepared for p in historical.revisions if "earlier" in p.prepared.text)
        catalog = json.loads((directory / "catalog.json").read_text())
        cited = await resolve_citation(
            ledger, directory, catalog, old.chunks[0].source, "test-evidence", old.chunks[0].text
        )
        assert cited["commit"] == "1" * 40 and cited["first_line"] == 1
        before = {p.revision.revision_id for p in current}
        second = await publish(plan, settings, directory, projection=backend)
        assert second["duplicate"] is True
        assert first["publication_checkpoints"] == second["publication_checkpoints"]
        assert before == {p.revision.revision_id for p in await ledger.current(settings.collection)}
        # Every original is retained separately, including retired files.
        assert len(catalog["originals"]) == 4
        for item in catalog["originals"].values():
            data = dict(item["revision"])
            data["recorded_at"] = datetime.fromisoformat(data["recorded_at"].replace("Z", "+00:00"))
            from chronorag.contracts.models import SourceRevision

            assert await ledger.original(SourceRevision(**data), budget())
        for field, value in [("commit", "0" * 40), ("path", "forged.py"), ("start_byte", 1)]:
            forged = copy.deepcopy(catalog)
            forged["sources"][old.revision.revision_id][field] = value
            with pytest.raises(ContractError, match="citation"):
                await resolve_citation(
                    ledger,
                    directory,
                    forged,
                    old.chunks[0].source,
                    "test-evidence",
                    old.chunks[0].text,
                )
        with pytest.raises(ContractError, match="collection"):
            await question(
                replace(settings, collection="other"), directory, "old.py", "old.py:earlier"
            )

    asyncio.run(run())


def test_partial_write_is_visible_and_rerun_reconciles(tmp_path):
    config = fixture(tmp_path, [{"source.py": b"def source(): pass\n"}])
    plan, settings, backend = plan_for(config), settings_for(tmp_path), Projection()
    backend.fail_once = True
    directory = tmp_path / "catalog"

    async def run():
        with pytest.raises(ChronoRAGError, match="incomplete"):
            await publish(plan, settings, directory, projection=backend)
        assert json.loads((directory / "catalog.json").read_text())["state"] == "partial"
        with pytest.raises(ContractError, match="complete"):
            await question(settings, directory, "source.py", "source.py:source")
        assert not await SQLiteSources(settings.ledger).current(settings.collection)
        result = await publish(plan, settings, directory, projection=backend)
        assert result["state"] == "complete"
        with pytest.raises(ContractError, match="ownership"):
            await publish(
                plan, replace(settings, collection="other"), directory, projection=backend
            )
        changed_backend = replace(settings, hydradb_uri="bolt://127.0.0.1:27687")
        with pytest.raises(ContractError, match="ownership"):
            await publish(plan, changed_backend, directory, projection=backend)
        with pytest.raises(ContractError, match="backend"):
            await question(changed_backend, directory, "source.py", "source.py:source")

    asyncio.run(run())


def test_cancellation_retains_uncertainty_for_reconciliation(tmp_path):
    config = fixture(tmp_path, [{"source.py": b"def source(): pass\n"}])
    plan, settings, backend = plan_for(config), settings_for(tmp_path), Projection()
    directory = tmp_path / "catalog"

    async def run():
        backend.block = True
        task = asyncio.create_task(publish(plan, settings, directory, projection=backend))
        await backend.started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert json.loads((directory / "catalog.json").read_text())["state"] == "partial"
        assert not await SQLiteSources(settings.ledger).current(settings.collection)
        backend.block = False
        assert (await publish(plan, settings, directory, projection=backend))["state"] == "complete"

    asyncio.run(run())


def test_resume_does_not_replay_checkpointed_historical_snapshot(tmp_path):
    config = fixture(
        tmp_path, [{"source.py": b"def before(): pass\n"}, {"source.py": b"def after(): pass\n"}]
    )
    plan, settings, backend = plan_for(config), settings_for(tmp_path), Projection()
    backend.fail_at = 2
    directory = tmp_path / "catalog"

    async def run():
        with pytest.raises(ChronoRAGError, match="incomplete"):
            await publish(plan, settings, directory, projection=backend)
        assert backend.commits == ["1" * 40, "2" * 40]
        await publish(plan, settings, directory, projection=backend)
        assert backend.commits == ["1" * 40, "2" * 40, "2" * 40]
        assert (await publish(plan, settings, directory, projection=backend))["duplicate"]
        assert backend.commits == ["1" * 40, "2" * 40, "2" * 40]

    asyncio.run(run())


def test_unreviewed_extraction_gold_cannot_be_scored(tmp_path):
    config = fixture(tmp_path, [{"source.py": b"def source(): pass\n"}])
    labels = tmp_path / "labels.json"
    labels.write_text('{"kind":"codeatlas_extraction_labels","review_status":"pending"}')
    with pytest.raises(ContractError, match="accepted independent"):
        assess(plan_for(config), labels)


def test_citation_keeps_inferred_candidate_qualifier(tmp_path):
    config = fixture(
        tmp_path, [{"pkg/client.py": b"from . import dep\n", "pkg/dep.py": b"VALUE=1\n"}]
    )
    plan, settings = plan_for(config), settings_for(tmp_path)
    directory = tmp_path / "catalog"

    async def run():
        await publish(plan, settings, directory, projection=Projection())
        ledger = SQLiteSources(settings.ledger)
        record = next(
            p for p in await ledger.current(settings.collection) if p.extraction.assertions
        )
        catalog = json.loads((directory / "catalog.json").read_bytes())
        chunk = record.chunks[0]
        citation = await resolve_citation(
            ledger, directory, catalog, chunk.source, "test", chunk.text
        )
        assert citation["relationship_origins"] == ["inferred"]

    asyncio.run(run())


def test_frozen_extraction_labels_and_review_metadata():
    root = Path(__file__).resolve().parents[2]
    protocol = json.loads(
        (root / "experiments/configs/requests-extraction-protocol-v1.json").read_bytes()
    )
    labels = root / "experiments/fixtures/requests-extraction-v1.json"
    assert sha256(labels.read_bytes()) == protocol["labels_sha256"]
    gold = json.loads(labels.read_bytes())
    assert gold["review_status"] == "accepted"
    assert protocol["review"]["type"] == "agent" and not protocol["review"]["human_review"]
    assert protocol["review"]["unresolved"] == 0
    assert protocol["review"]["labels_reviewed"] == 113
    assert protocol["scores_observed_at_freeze"] is False
    assert len(gold["files"]) == 10
    assert sum(len(f["relations"]) for f in gold["files"]) == 113
    canonical = json.dumps(gold["files"], sort_keys=True, separators=(",", ":")).encode()
    assert sha256(canonical) == protocol["label_content_sha256"]
    config = json.loads((root / "experiments/configs/requests-ingestion-v1.json").read_bytes())
    assert (
        sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode())
        == protocol["ingestion_config_sha256"]
    )


def test_extraction_metrics_penalize_wrong_facts_and_reject_hash_drift(tmp_path):
    config = fixture(tmp_path, [{"source.py": b"def source(): pass\n"}])
    plan = plan_for(config)
    gold = {
        "schema_version": 1,
        "kind": "codeatlas_extraction_labels",
        "version": "test-only",
        "scope_sha256": plan.scope_sha256,
        "scope_fingerprint_policy": "canonical-json-v1",
        "review_status": "accepted",
        "reviewed_by": "synthetic test reviewer",
        "targets": {"precision_min": 0.95, "recall_min": 0.85},
        "limitations": [],
        "files": [
            {
                "commit": "1" * 40,
                "path": "source.py",
                "source_sha256": sha256(b"def source(): pass\n"),
                "relations": [
                    {
                        "subject": "source.py",
                        "predicate": "DEFINES",
                        "object": "source.py:source",
                        "origin": "static",
                        "first_line": 1,
                        "last_line": 1,
                    }
                ],
            }
        ],
    }
    labels = tmp_path / "labels.json"
    labels.write_text(json.dumps(gold), encoding="utf-8")
    frozen = sha256(labels.read_bytes())
    result = assess(plan, labels, expected_sha256=frozen)
    assert result["true_positive"] == 1 and result["meets_targets"]
    gold["files"][0]["relations"][0]["object"] = "source.py:wrong"
    labels.write_text(json.dumps(gold), encoding="utf-8")
    with pytest.raises(ContractError, match="fingerprint"):
        assess(plan, labels, expected_sha256=frozen)
    wrong = assess(plan, labels)
    assert wrong["false_positive"] == wrong["false_negative"] == 1
    assert wrong["micro_precision"] == wrong["micro_recall"] == 0
    assert not wrong["meets_targets"]


def test_scope_cli_invalid_options_and_missing_cache_stay_off_stdout(tmp_path, capsys):
    assert main(["scope-check", "--config", "missing.json", "--unknown"]) == 2
    assert capsys.readouterr().out == ""
    code = main(
        ["scope-check", "--config", "missing.json", "--model-cache", str(tmp_path / "absent")]
    )
    captured = capsys.readouterr()
    assert code == 3 and captured.out == ""
    assert json.loads(captured.err)["code"] == "not_found"
