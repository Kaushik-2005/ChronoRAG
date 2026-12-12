import asyncio
from datetime import UTC, datetime
from unittest.mock import AsyncMock, patch

import pytest

pytest.importorskip("selfgraph")

from selfgraph import HydraDBStore, SelfGraph  # noqa: E402
from selfgraph.models import RetrievalResult as SDKResult  # noqa: E402
from selfgraph.models import SearchResult  # noqa: E402

from chronorag.adapters.selfgraph_retrieval import SelfGraphReader  # noqa: E402
from chronorag.contracts.budgets import BudgetTracker, ExecutionBudget  # noqa: E402
from chronorag.errors import ChronoRAGError, ContractError, ErrorCode  # noqa: E402


def test_lexical_sdk_call_has_no_graph_walk_or_embedding_stage():
    async def run():
        graph = SelfGraph(
            store=HydraDBStore("bolt://127.0.0.1:17687", auth=("neo4j", "placeholder")),
            namespace="chronorag-demo",
            level="light",
            max_tier="light",
        )
        reader = SelfGraphReader(graph, collection="demo")
        now = datetime.now(UTC)
        response = SearchResult.model_validate(
            {
                "query": "Acme",
                "hits": [
                    {
                        "kind": "passage",
                        "id": "chunk:fixture",
                        "score": 1.0,
                        "passage": {
                            "source_id": "source:fixture",
                            "source_version": "version:fixture",
                            "text": "Ann uses Acme.",
                            "section": "",
                        },
                    }
                ],
            }
        )
        search = AsyncMock(return_value=response)
        try:
            with (
                patch.object(graph, "search", search),
                patch.object(graph, "retrieve", AsyncMock()) as walk,
            ):
                hits = await reader.search(
                    "Acme",
                    limit=3,
                    as_of=now,
                    known_at=now,
                    budget=BudgetTracker(ExecutionBudget()),
                )
            assert hits[0].text == "Ann uses Acme."
            assert search.call_args.kwargs["kinds"] == ["passage"]
            assert search.call_args.kwargs["seeds"] == "bm25"
            assert search.call_args.kwargs["rerank"] == "off"
            walk.assert_not_called()
        finally:
            await graph.close()

    asyncio.run(run())


def test_sdk_graph_bounds_and_truncation_are_preserved():
    async def run():
        graph = SelfGraph(
            store=HydraDBStore("bolt://127.0.0.1:17687", auth=("neo4j", "placeholder")),
            namespace="chronorag-demo",
            level="light",
            max_tier="light",
        )
        response = SDKResult.model_validate(
            {
                "query": "Ann",
                "strategy": "bfs",
                "seeds": [],
                "subgraph": {},
                "context": "",
                "truncated": True,
            }
        )
        call = AsyncMock(return_value=response)
        limits = ExecutionBudget(max_nodes=5, max_tokens=100, max_candidates=20)
        tracker = BudgetTracker(limits)
        now = datetime.now(UTC)
        try:
            with patch.object(graph, "retrieve", call):
                read = await SelfGraphReader(graph, collection="demo").retrieve(
                    "Ann",
                    depth=2,
                    limit=20,
                    as_of=now,
                    known_at=now,
                    budget=tracker,
                )
            assert read.truncated
            assert call.call_args.kwargs["max_nodes"] == 5
            assert call.call_args.kwargs["depth"] == 2
            assert call.call_args.kwargs["budget_tokens"] == 100
            assert tracker.usage.tokens == 100
        finally:
            await graph.close()

    asyncio.run(run())


def test_sdk_errors_and_cancellation_keep_distinct_meanings():
    async def run():
        graph = SelfGraph(
            store=HydraDBStore("bolt://127.0.0.1:17687", auth=("neo4j", "placeholder")),
            namespace="chronorag-demo",
            level="light",
            max_tier="light",
        )
        reader = SelfGraphReader(graph, collection="demo")
        now = datetime.now(UTC)
        try:
            with patch.object(
                graph, "search", AsyncMock(side_effect=RuntimeError("private detail"))
            ):
                with pytest.raises(ChronoRAGError) as caught:
                    await reader.search(
                        "Ann",
                        limit=1,
                        as_of=now,
                        known_at=now,
                        budget=BudgetTracker(ExecutionBudget()),
                    )
                assert caught.value.code is ErrorCode.BACKEND_FAILURE
                assert "private detail" not in str(caught.value)
                assert isinstance(caught.value.__cause__, RuntimeError)
            with patch.object(graph, "search", AsyncMock(side_effect=asyncio.CancelledError)):
                with pytest.raises(asyncio.CancelledError):
                    await reader.search(
                        "Ann",
                        limit=1,
                        as_of=now,
                        known_at=now,
                        budget=BudgetTracker(ExecutionBudget()),
                    )
            with pytest.raises(ContractError):
                SelfGraphReader(graph, collection="other")
        finally:
            await graph.close()

    asyncio.run(run())
