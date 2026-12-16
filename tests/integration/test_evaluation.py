"""Opt-in application-facing evaluation of temporal updates, depth and isolation."""

import asyncio
import json
import os
from dataclasses import replace
from pathlib import Path

import pytest

from chronorag.contracts.models import Strategy
from chronorag.evaluation.config import load_config
from chronorag.evaluation.contracts import Condition
from chronorag.evaluation.datasets import load_dataset
from chronorag.evaluation.runner import run

pytestmark = [pytest.mark.integration, pytest.mark.network, pytest.mark.credentials]


def test_real_evaluation_temporal_depth_deletion_and_isolation(tmp_path, monkeypatch):
    uri, token = os.getenv("CHRONORAG_TEST_HYDRADB_URI"), os.getenv("CHRONORAG_TEST_HYDRADB_TOKEN")
    if not uri or not token or os.getenv("CHRONORAG_TEST_ISOLATED") != "1":
        pytest.skip("set isolated HydraDB test URI, token and isolation flag")
    pytest.importorskip("selfgraph")
    from chronorag.adapters.evaluation import ApplicationBackendFactory

    monkeypatch.setenv("CHRONORAG_EVALUATION_ISOLATED", "1")
    monkeypatch.setenv("CHRONORAG_HYDRADB_URI", uri)
    monkeypatch.setenv("CHRONORAG_HYDRADB_TOKEN", token)
    root = Path(__file__).resolve().parents[2]
    config = replace(
        load_config(root / "experiments/configs/smoke.toml"),
        output=tmp_path,
        conditions=(
            Condition("temporal", Strategy.TEMPORAL),
            Condition("depth-one", Strategy.GRAPH, depth=1),
            Condition("drop-time", Strategy.GRAPH, temporal_policy="drop"),
        ),
    )
    dataset = load_dataset(config)

    async def execute():
        first, report = await run(config, dataset, ApplicationBackendFactory())
        assert report["state"] == "complete" and report["requested"] == 27
        rows = {
            (r["case"], r["condition"]): r
            for r in map(json.loads, (first / "queries.jsonl").read_text().splitlines())
        }
        assert rows["path", "depth-one"]["status"] == "empty"
        for case in ("valid-history", "recorded-history"):
            temporal = rows[case, "temporal"]
            assert temporal["metrics"]["recall"] == 1
            assert temporal["metrics"]["temporal_accuracy"] == 1
            assert any(e["document"] == "storage@v1" for e in temporal["evidence"])
            assert rows[case, "drop-time"]["metrics"]["recall"] == 0
        assert rows["deleted", "temporal"]["status"] == "empty"
        assert rows["unsupported-entity", "temporal"]["status"] == "empty"
        assert all(e["source_valid"] for r in rows.values() for e in r["evidence"])
        # A second run has a distinct namespace and source IDs, with the same logical gold.
        second_config = replace(
            config, case_ids=("gateway-current",), conditions=(config.conditions[0],)
        )
        second, result = await run(second_config, dataset, ApplicationBackendFactory())
        assert result["state"] == "complete"
        manifests = [json.loads((path / "manifest.json").read_text()) for path in (first, second)]
        assert manifests[0]["corpora"][0]["collection"] != manifests[1]["corpora"][0]["collection"]
        assert json.loads((second / "queries.jsonl").read_text())["metrics"]["recall"] == 1

    asyncio.run(execute())
