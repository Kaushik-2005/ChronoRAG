"""CodeAtlas fixture, static analysis, CLI boundaries and real graph demonstration."""

import asyncio
import json
import os
import uuid
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import unquote, urlparse

import pytest

from apps.codeatlas.__main__ import main
from apps.codeatlas.application import ingest, load_manifest, question
from apps.codeatlas.extraction import Relation, relations
from apps.codeatlas.fixture import create
from apps.codeatlas.repository import git, snapshot
from chronorag.config import Settings
from chronorag.errors import ContractError


def test_fixture_is_pinned_and_does_not_check_out_source(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "must-not-use"))
    first = load_manifest(create(tmp_path / "one"))
    second = load_manifest(create(tmp_path / "two"))
    assert first.revisions == second.revisions
    assert not (first.repository / "gateway.py").exists()
    files = asyncio.run(snapshot(first.repository, first.revisions[0].commit, first.paths))
    assert b"import redis_store" in files["gateway.py"]
    assert asyncio.run(git(first.repository, "status", "--porcelain")) == b""


@pytest.mark.parametrize(
    "commit,path", [("HEAD", "gateway.py"), ("0" * 40, "../secret"), ("0" * 40, "C:/secret")]
)
def test_invalid_snapshot_arguments_fail_before_git(tmp_path, commit, path):
    with pytest.raises(ContractError):
        asyncio.run(snapshot(tmp_path, commit, (path,)))


def test_ast_observation_does_not_claim_dynamic_calls_or_external_imports():
    text = (
        "import store as alias\nimport external\nfrom . import unresolved\n"
        "\ndef lookup():\n    alias.read()\n"
    )
    assert relations("gateway.py", text, {"gateway.py", "store.py"}) == (
        Relation("gateway.py", "DEFINES", "gateway.py:lookup"),
        Relation("gateway.py", "IMPORTS", "store.py"),
    )
    assert relations("note.txt", "not Python", set()) == ()
    with pytest.raises(ContractError):
        relations("bad.py", "def (", {"bad.py"})


def test_cli_help_and_bad_manifest_do_not_connect(tmp_path, capsys):
    assert main(["--help"]) == 0
    capsys.readouterr()
    bad = tmp_path / "bad.json"
    bad.write_text('{"schema_version":9}')
    with pytest.raises(ContractError):
        load_manifest(bad)
    create(tmp_path / "fixture")
    assert main(["fixture", str(tmp_path / "fixture")]) == 2
    assert json.loads(capsys.readouterr().err)["code"] == "invalid_input"


@pytest.mark.integration
@pytest.mark.network
@pytest.mark.credentials
def test_codeatlas_labeled_real_demo(tmp_path, monkeypatch):
    uri, token = os.getenv("CHRONORAG_TEST_HYDRADB_URI"), os.getenv("CHRONORAG_TEST_HYDRADB_TOKEN")
    if not uri or not token or os.getenv("CHRONORAG_TEST_ISOLATED") != "1":
        pytest.skip("set isolated HydraDB test URI, token and isolation flag")
    pytest.importorskip("selfgraph")
    manifest = load_manifest(create(tmp_path / "fixture"))
    settings = Settings(
        "atlas-" + uuid.uuid4().hex,
        tmp_path / "ledger.sqlite3",
        uri,
        token,
        trace_dir=tmp_path / "traces",
    )
    catalog = tmp_path / "catalog"

    async def execute():
        receipt = await ingest(manifest, settings, catalog)
        assert receipt["sources"] == 12
        # Labels are test expectations, never passed to extraction or query execution.
        cases = [
            ("dependency", "gateway.py", "hydra_store.py", None, {"gateway.py"}),
            ("impact", "gateway.py", "hydra_store.py", None, {"gateway.py"}),
            (
                "history",
                "gateway.py",
                "redis_store.py",
                datetime(2022, 1, 1, tzinfo=UTC),
                {"gateway.py"},
            ),
            ("decision", "issue:1", "gateway.py", None, {"issue.txt", "decision.txt"}),
            ("pull-request", "pull:1", "gateway.py", None, {"pull.txt", "decision.txt"}),
            ("symbol", "gateway.py", "gateway.py:lookup", None, {"gateway.py"}),
        ]
        results = []
        for label, start, end, date, expected in cases:
            result = await question(settings, catalog, start, end, date)
            assert not result["abstained"], (label, result)
            assert result["state"] == "complete", (label, result)
            assert result["trace_state"] == "complete"
            assert expected <= {c["path"] for c in result["citations"]}
            for citation in result["citations"]:
                path = (
                    unquote(urlparse(citation["source_url"]).path).lstrip("/")
                    if os.name == "nt"
                    else unquote(urlparse(citation["source_url"]).path)
                )
                assert citation["quote"] in Path(path).read_text()
            results.append(result)
        assert manifest.revisions[0].commit in {c["commit"] for c in results[2]["citations"]}
        assert manifest.revisions[1].commit in {c["commit"] for c in results[0]["citations"]}
        with pytest.raises(ContractError, match="collection"):
            await question(
                replace(settings, collection="another"), catalog, "gateway.py", "hydra_store.py"
            )
        # A modified retained source must never be returned as a valid citation.
        cited = results[0]["citations"][0]["source_url"]
        parsed = unquote(urlparse(cited).path)
        source = Path(parsed.lstrip("/") if os.name == "nt" else parsed)
        old = source.read_bytes()
        source.write_bytes(b"tampered")
        try:
            with pytest.raises(ContractError, match="citation"):
                await question(settings, catalog, "gateway.py", "hydra_store.py")
        finally:
            source.write_bytes(old)
        catalog_path = catalog / "catalog.json"
        saved_catalog = catalog_path.read_bytes()
        forged = json.loads(saved_catalog)
        for record in forged["sources"].values():
            record["commit"] = "0" * 40
        catalog_path.write_text(json.dumps(forged))
        try:
            with pytest.raises(ContractError, match="citation"):
                await question(settings, catalog, "gateway.py", "hydra_store.py")
        finally:
            catalog_path.write_bytes(saved_catalog)
        return results

    results = asyncio.run(execute())
    assert len({r["query_id"] for r in results}) == 6
