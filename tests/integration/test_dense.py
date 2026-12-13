"""Opt-in cached-model acceptance. Downloads are an explicit setup step."""

import asyncio
import json
import os
import uuid
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

pytestmark = pytest.mark.integration


def model_cache():
    value = os.getenv("CHRONORAG_TEST_MODEL_CACHE")
    if not value:
        pytest.skip("set CHRONORAG_TEST_MODEL_CACHE to the prepared pinned model cache")
    pytest.importorskip("sentence_transformers")
    pytest.importorskip("qdrant_client")
    return Path(value)


def test_real_local_model_vectors_and_semantic_passage_search(tmp_path, monkeypatch):
    cache = model_cache()
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    from chronorag.adapters.qdrant_local import QdrantLocalSearch
    from chronorag.adapters.sentence_transformers import SentenceTransformerEmbedder
    from chronorag.adapters.sqlite_sources import SQLiteSources
    from chronorag.contracts.budgets import BudgetTracker, ExecutionBudget
    from chronorag.contracts.models import (
        Chunk,
        ExtractionResult,
        IngestionReceipt,
        Query,
        ResultState,
        SourceDocument,
        SourceRef,
        StoreWrite,
        Strategy,
        WriteState,
    )
    from chronorag.ingestion.preparation import chunk_id
    from chronorag.ingestion.records import PreparedRevision
    from chronorag.retrieval.dense import DenseRetriever

    def budget():
        return BudgetTracker(ExecutionBudget(timeout_seconds=120))

    async def publish(ledger, locator, text, upstream="r1"):
        revision = await ledger.retain(
            SourceDocument("demo", locator, upstream, text.encode(), "text/plain"), budget()
        )
        source = SourceRef(
            "demo",
            revision.source_id,
            revision.revision_id,
            chunk_id(revision.revision_id, "fixture:v1", 0, len(text), text),
        )
        prepared = PreparedRevision(
            revision,
            text,
            (Chunk(source, text, 0, len(text), "fixture:v1"),),
            ExtractionResult((), ()),
            "fixture:v1",
        )
        receipt = IngestionReceipt(
            revision,
            frozenset({"ledger", "graph"}),
            (
                StoreWrite("ledger", WriteState.COMPLETE),
                StoreWrite("graph", WriteState.COMPLETE),
            ),
        )
        await ledger.stage(prepared, receipt)
        await ledger.record(receipt, publish=True)
        return prepared

    async def run():
        ledger = SQLiteSources(tmp_path / "ledger.sqlite3")
        password = await publish(
            ledger, "fixture:password", "Use the recovery email to reset your password."
        )
        wheel = await publish(
            ledger, "fixture:wheel", "A punctured wheel is repaired by fitting a spare tire."
        )
        garden = await publish(
            ledger, "fixture:garden", "Water the roses every morning to keep the garden healthy."
        )
        embedder = SentenceTransformerEmbedder(cache)
        vectors = await embedder.embed(["A spare wheel fixes a puncture."], budget())
        assert len(vectors[0]) == 384
        assert sum(value * value for value in vectors[0]) == pytest.approx(1.0, abs=1e-5)
        dense = DenseRetriever(ledger, embedder, QdrantLocalSearch())
        query = Query(
            "semantic",
            "demo",
            "forgotten login credentials",
            Strategy.DENSE,
            budget=ExecutionBudget(timeout_seconds=120),
        )
        result = await dense.retrieve(query, budget())
        assert result.state is ResultState.COMPLETE
        assert result.evidence[0].source.revision_id == password.revision.revision_id
        for item in result.evidence:
            assert (await ledger.resolve(item.source, budget())).text == item.text
        updated = await publish(ledger, "fixture:password", "Orchids need indirect sunlight.", "r2")
        current = await dense.retrieve(query, budget())
        assert password.revision.revision_id not in {e.source.revision_id for e in current.evidence}
        for record in (updated, wheel, garden):
            await ledger.tombstone("demo", record.revision.source_id)
            await ledger.record_deletion(
                record.revision.source_id, StoreWrite("graph", WriteState.COMPLETE)
            )
        assert (await dense.retrieve(query, budget())).state is ResultState.EMPTY

    asyncio.run(run())


@pytest.mark.network
@pytest.mark.credentials
def test_real_cli_dense_is_independent_and_hybrid_uses_both_branches(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("CHRONORAG_TRACE_DIR", str(tmp_path / "traces"))
    cache = model_cache()
    uri = os.getenv("CHRONORAG_TEST_HYDRADB_URI")
    token = os.getenv("CHRONORAG_TEST_HYDRADB_TOKEN")
    if not uri or not token or os.getenv("CHRONORAG_TEST_ISOLATED") != "1":
        pytest.skip("set the isolated HydraDB test URI, token and explicit isolation flag")
    from chronorag.adapters.selfgraph_retrieval import SelfGraphReader
    from chronorag.cli import main

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("CHRONORAG_HYDRADB_TOKEN", token)
    collection = f"m3-dense-{uuid.uuid4().hex[:12]}"
    ledger = tmp_path / "ledger.sqlite3"
    options = [
        "--collection",
        collection,
        "--ledger",
        str(ledger),
        "--hydradb-uri",
        uri,
        "--timeout",
        "120",
    ]
    path = tmp_path / "password.txt"
    path.write_text("Use the recovery email to reset your password.", encoding="utf-8")
    assert main(["ingest", str(path), "--revision", "r1", *options]) == 0
    receipt = json.loads(capsys.readouterr().out)
    for name, text in (
        ("wheel", "A punctured wheel is repaired by fitting a spare tire."),
        ("garden", "Water the roses every morning to keep the garden healthy."),
    ):
        source = tmp_path / f"{name}.txt"
        source.write_text(text, encoding="utf-8")
        assert main(["ingest", str(source), "--revision", "r1", *options]) == 0
        capsys.readouterr()

    dense_options = [
        "--collection",
        collection,
        "--ledger",
        str(ledger),
        "--model-cache",
        str(cache),
        "--strategy",
        "dense",
        "--timeout",
        "120",
    ]
    monkeypatch.delenv("CHRONORAG_HYDRADB_URI", raising=False)
    monkeypatch.delenv("CHRONORAG_HYDRADB_TOKEN", raising=False)
    with patch.object(
        SelfGraphReader, "search", AsyncMock(side_effect=AssertionError("unexpected graph read"))
    ) as search:
        assert main(["retrieve", "forgotten login credentials", *dense_options]) == 0
        result = json.loads(capsys.readouterr().out)
        assert result["evidence"][0]["source"]["revision_id"] == receipt["revision_id"]
        search.assert_not_called()
    monkeypatch.setenv("CHRONORAG_HYDRADB_TOKEN", token)
    assert main(["retrieve", "forgotten login credentials", "--strategy", "lexical", *options]) == 0
    assert json.loads(capsys.readouterr().out)["state"] == "empty"
    assert (
        main(
            [
                "retrieve",
                "reset password",
                "--strategy",
                "hybrid",
                "--model-cache",
                str(cache),
                *options,
            ]
        )
        == 0
    )
    hybrid = json.loads(capsys.readouterr().out)
    assert hybrid["state"] == "complete"
    assert hybrid["evidence"][0]["source"]["revision_id"] == receipt["revision_id"]
    assert hybrid["evidence"][0]["score"] == pytest.approx(2 / 61)
    assert all(item["strategy"] == "hybrid" for item in hybrid["evidence"])
