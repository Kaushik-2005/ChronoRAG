"""Labeled, opt-in retrieval fixtures for a disposable HydraDB deployment."""

import asyncio
import os
import uuid
from datetime import UTC, datetime

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.network, pytest.mark.credentials]


def test_hydradb_retrieval_and_temporal_boundaries(tmp_path):
    uri = os.getenv("CHRONORAG_TEST_HYDRADB_URI")
    token = os.getenv("CHRONORAG_TEST_HYDRADB_TOKEN")
    if not uri or not token or os.getenv("CHRONORAG_TEST_ISOLATED") != "1":
        pytest.skip("set the isolated HydraDB test URI, token and explicit isolation flag")
    pytest.importorskip("selfgraph")

    from chronorag.adapters.selfgraph_ingestion import SelfGraphChunker, SelfGraphHydraDBProjection
    from chronorag.adapters.selfgraph_retrieval import SelfGraphReader
    from chronorag.adapters.sqlite_sources import SQLiteSources
    from chronorag.contracts.budgets import BudgetTracker, ExecutionBudget
    from chronorag.contracts.identity import entity_id
    from chronorag.contracts.models import (
        Assertion,
        Entity,
        ExtractionResult,
        Query,
        SourceDocument,
        Strategy,
    )
    from chronorag.contracts.temporal import TemporalQuery, Validity
    from chronorag.ingestion.pipeline import IngestionPipeline
    from chronorag.ingestion.preparation import assertion_id
    from chronorag.retrieval.engines import GraphRetriever, LexicalRetriever

    def budget():
        return BudgetTracker(ExecutionBudget(timeout_seconds=30))

    collection = f"m3-{uuid.uuid4().hex[:16]}"
    old = datetime(2020, 1, 1, tzinfo=UTC)
    change = datetime(2022, 1, 1, tzinfo=UTC)

    class Facts:
        async def extract(self, chunks, budget):
            employer = "Globex" if "Globex" in chunks[0].text else "Acme"
            entities = tuple(
                Entity(
                    collection,
                    entity_id(collection, "Thing", f"fixture:{name}"),
                    "Thing",
                    f"fixture:{name}",
                    name,
                )
                for name in ("Ann", employer, "HydraDB")
            )
            validity = Validity(change) if employer == "Globex" else Validity(old, change)
            edges = (
                (entities[0], entities[1]),
                (entities[1], entities[2]),
                (entities[2], entities[2]),
            )
            assertions = tuple(
                Assertion(
                    collection,
                    assertion_id(
                        chunks[0].source, "fixture:v1", left.id, "RELATED_TO", right.id, validity
                    ),
                    left.id,
                    "RELATED_TO",
                    right.id,
                    (chunks[0].source,),
                    validity,
                    datetime.now(UTC),
                    "fixture:v1",
                )
                for left, right in edges
            )
            return ExtractionResult(entities, assertions)

    async def run():
        ledger = SQLiteSources(tmp_path / "sources.sqlite3")
        projection = SelfGraphHydraDBProjection(
            uri=uri, token=token, collection=collection, canonical_time_filters=True
        )
        reader = SelfGraphReader(projection.graph, collection=collection)
        pipeline = IngestionPipeline(
            ledger, SelfGraphChunker(), Facts(), projection, extraction_version="fixture:v1"
        )
        graph, lexical = GraphRetriever(ledger, reader), LexicalRetriever(ledger, reader)
        try:
            await projection.initialize(budget())
            first = await pipeline.ingest(
                SourceDocument(
                    collection,
                    "fixture:team.md",
                    "r1",
                    b"Ann works at Acme. Acme uses HydraDB.",
                    "text/markdown",
                ),
                budget(),
            )
            assert first.ready_to_publish
            known_before_update = datetime.now(UTC)
            lexical_query = Query("lexical", collection, "Acme", Strategy.LEXICAL)
            found = await lexical.retrieve(lexical_query, budget())
            assert [item.text for item in found.evidence] == [
                "Ann works at Acme. Acme uses HydraDB."
            ]
            for item in found.evidence:
                assert (await ledger.resolve(item.source, budget())).text == item.text
            temporal = Query(
                "historical",
                collection,
                "Ann",
                Strategy.TEMPORAL,
                TemporalQuery(datetime(2021, 1, 1, tzinfo=UTC)),
            )
            historical = await graph.retrieve(temporal, budget())
            assert historical.evidence
            assert {e.source.revision_id for e in historical.evidence} == {
                first.revision.revision_id
            }
            second = await pipeline.ingest(
                SourceDocument(
                    collection,
                    "fixture:team.md",
                    "r2",
                    b"Ann works at Globex. Globex uses HydraDB.",
                    "text/markdown",
                ),
                budget(),
            )
            assert second.ready_to_publish
            query = Query("graph", collection, "Ann", Strategy.GRAPH)
            current = await graph.retrieve(query, budget())
            assert current.evidence
            assert {e.source.revision_id for e in current.evidence} == {second.revision.revision_id}
            start = entity_id(collection, "Thing", "fixture:Ann")
            end = entity_id(collection, "Thing", "fixture:HydraDB")
            path = await graph.find_path(query, start, end, budget())
            assert path.evidence
            middle = entity_id(collection, "Thing", "fixture:Globex")
            assert all(e.path.entity_ids == (start, middle, end) for e in path.evidence)
            historical_after_update = await graph.retrieve(temporal, budget())
            assert historical_after_update.evidence
            assert {e.source.revision_id for e in historical_after_update.evidence} == {
                first.revision.revision_id
            }
            past_path = await graph.find_path(temporal, start, end, budget())
            old_middle = entity_id(collection, "Thing", "fixture:Acme")
            assert past_path.evidence
            assert all(e.path.entity_ids == (start, old_middle, end) for e in past_path.evidence)
            known_query = Query(
                "known",
                collection,
                "Ann",
                Strategy.TEMPORAL,
                TemporalQuery(datetime(2021, 1, 1, tzinfo=UTC), known_before_update),
            )
            assert (await graph.retrieve(known_query, budget())).evidence
            boundary = Query(
                "boundary", collection, "Ann", Strategy.TEMPORAL, TemporalQuery(change)
            )
            assert {
                e.source.revision_id for e in (await graph.retrieve(boundary, budget())).evidence
            } == {second.revision.revision_id}
            await pipeline.delete(collection, second.revision.source_id, budget())
            assert not (
                await lexical.retrieve(
                    Query("gone", collection, "Globex", Strategy.LEXICAL), budget()
                )
            ).evidence
        finally:
            await projection.close()

    asyncio.run(run())


def test_cli_ingest_and_lexical_retrieve(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("CHRONORAG_TRACE_DIR", str(tmp_path / "traces"))
    uri = os.getenv("CHRONORAG_TEST_HYDRADB_URI")
    token = os.getenv("CHRONORAG_TEST_HYDRADB_TOKEN")
    if not uri or not token or os.getenv("CHRONORAG_TEST_ISOLATED") != "1":
        pytest.skip("set the isolated HydraDB test URI, token and explicit isolation flag")
    pytest.importorskip("selfgraph")
    import json

    from chronorag.cli import main

    monkeypatch.setenv("CHRONORAG_HYDRADB_TOKEN", token)
    collection = f"m3-cli-{uuid.uuid4().hex[:12]}"
    path = tmp_path / "note.txt"
    path.write_text("Ann uses Acme.", encoding="utf-8")
    ledger = tmp_path / "sources.sqlite3"
    options = ["--collection", collection, "--ledger", str(ledger), "--hydradb-uri", uri]
    assert main(["ingest", str(path), "--revision", "fixture:r1", *options]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["ready_to_publish"]
    assert main(["retrieve", "Acme", "--strategy", "lexical", *options]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["state"] == "complete"
    assert result["evidence"][0]["text"] == "Ann uses Acme."
    assert result["evidence"][0]["source"]["revision_id"] == receipt["revision_id"]
    assert (
        main(
            [
                "retrieve",
                "Ann",
                "--strategy",
                "temporal",
                "--as-of",
                "2021-01-01T00:00:00Z",
                *options,
            ]
        )
        == 7
    )
    temporal = json.loads(capsys.readouterr().out)
    assert temporal["state"] == "partial"
    assert any(d["component"] == "unknown_validity" for d in temporal["diagnostics"])
