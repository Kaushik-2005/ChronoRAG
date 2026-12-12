"""ChronoRAG CLI. Results go to stdout; safe errors go to stderr."""

import argparse
import asyncio
import json
import sys
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol

from chronorag.config import Settings, load_settings
from chronorag.contracts.budgets import BudgetTracker, ExecutionBudget
from chronorag.contracts.identity import validate_id
from chronorag.contracts.models import (
    IngestionReceipt,
    Query,
    ResultState,
    RetrievalResult,
    Strategy,
)
from chronorag.contracts.serialization import dump_result
from chronorag.contracts.temporal import TemporalQuery, parse_timestamp, timestamp
from chronorag.errors import ChronoRAGError, ContractError, ErrorCode

EXIT_CODES = {
    ErrorCode.INVALID_INPUT: 2,
    ErrorCode.NOT_FOUND: 3,
    ErrorCode.UNSUPPORTED: 4,
    ErrorCode.TIMEOUT: 5,
    ErrorCode.BACKEND_FAILURE: 6,
    ErrorCode.PARTIAL_WRITE: 7,
    ErrorCode.BUDGET_EXHAUSTED: 8,
    ErrorCode.CONFLICT: 9,
}


class CLIApplication(Protocol):
    async def ingest(
        self,
        path: Path,
        *,
        root: Path,
        revision: str,
        budget: BudgetTracker,
    ) -> IngestionReceipt: ...

    async def retrieve(
        self,
        query: Query,
        budget: BudgetTracker,
        *,
        depth: int = 2,
        start: str | None = None,
        end: str | None = None,
    ) -> RetrievalResult: ...

    async def close(self) -> None: ...


def build_application(settings: Settings) -> CLIApplication:
    try:
        from chronorag.app import Application

        return Application(settings)
    except ImportError as error:
        raise ChronoRAGError(ErrorCode.UNSUPPORTED, "install the hydradb project extra") from error


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="chronorag", allow_abbrev=False)
    commands = root.add_subparsers(dest="command", required=True)
    for name in ("ingest", "retrieve"):
        command = commands.add_parser(name, allow_abbrev=False)
        command.add_argument("--collection", required=True)
        command.add_argument("--ledger")
        command.add_argument("--hydradb-uri")
        command.add_argument("--config")
        command.add_argument("--timeout", type=float, default=30.0)
        if name == "ingest":
            command.add_argument("path", type=Path)
            command.add_argument("--root", type=Path)
            command.add_argument("--revision", required=True)
        else:
            command.add_argument("query")
            command.add_argument(
                "--strategy", choices=[s.value for s in Strategy], default="lexical"
            )
            command.add_argument("--limit", type=int, default=20)
            command.add_argument("--depth", type=int, choices=range(1, 5), default=2)
            command.add_argument("--as-of", type=parse_timestamp)
            command.add_argument("--known-at", type=parse_timestamp)
            command.add_argument("--query-id", default=None)
            command.add_argument("--model-cache")
            command.add_argument("--from-entity")
            command.add_argument("--to-entity")
    return root


def dump_receipt(receipt: IngestionReceipt) -> str:
    revision = receipt.revision
    return json.dumps(
        {
            "schema_version": 1,
            "kind": "ingestion_receipt",
            "collection": revision.collection,
            "source_id": revision.source_id,
            "revision_id": revision.revision_id,
            "original_uri": revision.original_uri,
            "upstream_revision": revision.upstream_revision,
            "recorded_at": timestamp(revision.recorded_at),
            "normalization_version": revision.normalization_version,
            "ready_to_publish": receipt.ready_to_publish,
            "required_stores": sorted(receipt.required_stores),
            "writes": [
                {
                    "store": w.store,
                    "state": w.state.value,
                    "diagnostic": {
                        "code": w.diagnostic.code.value,
                        "component": w.diagnostic.component,
                        "retryable": w.diagnostic.retryable,
                    }
                    if w.diagnostic
                    else None,
                }
                for w in receipt.writes
            ],
        },
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
    )


async def execute(
    arguments: argparse.Namespace,
    factory: Callable[[Settings], CLIApplication],
) -> tuple[str, int]:
    limits = ExecutionBudget(timeout_seconds=arguments.timeout)
    query = None
    if arguments.command == "retrieve":
        if not arguments.query.strip():
            raise ContractError("query must contain non-whitespace text")
        strategy = Strategy(arguments.strategy)
        if strategy is Strategy.AUTO:
            raise ChronoRAGError(ErrorCode.UNSUPPORTED, "retrieval strategy is not configured")
        if bool(arguments.from_entity) != bool(arguments.to_entity):
            raise ContractError("provide both --from-entity and --to-entity")
        if arguments.from_entity and strategy not in {Strategy.GRAPH, Strategy.TEMPORAL}:
            raise ContractError("path endpoints require graph or temporal retrieval")
        if arguments.from_entity:
            validate_id(arguments.from_entity, "entity")
            validate_id(arguments.to_entity, "entity")
        if arguments.limit > 100:
            raise ContractError("retrieval limit cannot exceed 100")
        if strategy is not Strategy.TEMPORAL and (
            arguments.as_of is not None or arguments.known_at is not None
        ):
            raise ChronoRAGError(ErrorCode.UNSUPPORTED, "use temporal retrieval for time cutoffs")
        query = Query(
            arguments.query_id or uuid.uuid4().hex,
            arguments.collection,
            arguments.query,
            strategy,
            TemporalQuery(arguments.as_of, arguments.known_at),
            limits,
            arguments.limit,
        )
    settings = load_settings(
        collection=arguments.collection,
        ledger=arguments.ledger,
        hydradb_uri=arguments.hydradb_uri,
        config_path=arguments.config,
        model_cache=getattr(arguments, "model_cache", None),
        require_graph=query is None or query.strategy is not Strategy.DENSE,
    )
    application = factory(settings)
    budget = BudgetTracker(limits)
    try:
        async with asyncio.timeout(budget.remaining_seconds):
            if query is not None:
                result = await application.retrieve(
                    query,
                    budget,
                    depth=arguments.depth,
                    start=arguments.from_entity,
                    end=arguments.to_entity,
                )
                return dump_result(result), 7 if result.state is ResultState.PARTIAL else 0
            path = arguments.path.resolve()
            receipt = await application.ingest(
                path,
                root=arguments.root or path.parent,
                revision=arguments.revision,
                budget=budget,
            )
            return dump_receipt(receipt), 0 if receipt.ready_to_publish else 7
    except TimeoutError as error:
        raise ChronoRAGError(ErrorCode.TIMEOUT, "command deadline exceeded") from error
    finally:
        primary_error = sys.exception()
        try:
            async with asyncio.timeout(5):
                await application.close()
        except Exception as cleanup_error:
            if primary_error is None:
                raise ChronoRAGError(
                    ErrorCode.BACKEND_FAILURE, "application cleanup failed"
                ) from cleanup_error


def main(
    argv: Sequence[str] | None = None,
    *,
    application_factory: Callable[[Settings], CLIApplication] = build_application,
) -> int:
    try:
        arguments = parser().parse_args(argv)
        output, status = asyncio.run(execute(arguments, application_factory))
        print(output)
        return status
    except SystemExit as exit_error:
        return int(exit_error.code or 0)
    except (KeyboardInterrupt, asyncio.CancelledError):
        return 130
    except OSError:
        public_error = ChronoRAGError(
            ErrorCode.NOT_FOUND, "source or local resource is unavailable"
        )
    except ChronoRAGError as caught:
        public_error = caught
    print(
        json.dumps(
            {
                "schema_version": 1,
                "kind": "error",
                "code": public_error.code.value,
                "message": str(public_error),
            },
            sort_keys=True,
        ),
        file=sys.stderr,
    )
    return EXIT_CODES[public_error.code]


if __name__ == "__main__":
    raise SystemExit(main())
