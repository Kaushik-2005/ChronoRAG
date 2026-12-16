"""ChronoRAG CLI. Results go to stdout; safe errors go to stderr."""

import argparse
import asyncio
import json
import os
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
from chronorag.generation.contracts import AnswerResult, GenerationPolicy
from chronorag.generation.serialization import dump_answer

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
    async def ask(
        self,
        query: Query,
        budget: BudgetTracker,
        *,
        depth: int = 2,
        start: str | None = None,
        end: str | None = None,
        step_timeout: float | None = None,
        allow_fallback: bool = True,
        policy: GenerationPolicy | None = None,
        functional_predicates: tuple[str, ...] = (),
    ) -> AnswerResult: ...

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
        step_timeout: float | None = None,
        allow_fallback: bool = True,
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
    for name in ("ingest", "retrieve", "ask"):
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
                "--strategy",
                choices=[s.value for s in Strategy],
                default="auto" if name == "ask" else "lexical",
            )
            command.add_argument("--limit", type=int, default=20)
            command.add_argument("--depth", type=int, choices=range(1, 5), default=2)
            command.add_argument("--as-of", type=parse_timestamp)
            command.add_argument("--known-at", type=parse_timestamp)
            command.add_argument("--query-id", default=None)
            command.add_argument("--model-cache")
            command.add_argument("--trace-dir")
            command.add_argument("--step-timeout", type=float)
            command.add_argument("--no-fallback", action="store_true")
            for option, default in (
                ("calls", 16),
                ("candidates", 300),
                ("tokens", 6000 if name == "ask" else 3000),
                ("retries", 1),
                ("nodes", 200),
            ):
                command.add_argument(f"--max-{option}", type=int, default=default)
            command.add_argument("--concurrency", type=int, default=4)
            command.add_argument("--from-entity")
            command.add_argument("--to-entity")
            if name == "ask":
                command.add_argument("--context-tokens", type=int, default=1200)
                command.add_argument("--output-tokens", type=int, default=1024)
                command.add_argument("--corrections", type=int, choices=range(3), default=1)
                command.add_argument("--functional-predicate", action="append", default=[])
    trace = commands.add_parser("trace", allow_abbrev=False)
    trace.add_argument("query_id")
    trace.add_argument("--trace-dir")
    evaluate = commands.add_parser("evaluate", allow_abbrev=False)
    evaluate.add_argument("--config", type=Path, required=True)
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
    if arguments.command == "evaluate":
        from chronorag.adapters.evaluation import ApplicationBackendFactory
        from chronorag.evaluation.config import load_config
        from chronorag.evaluation.datasets import load_dataset
        from chronorag.evaluation.runner import run

        config = load_config(arguments.config)
        dataset = load_dataset(config)
        run_directory, report = await run(config, dataset, ApplicationBackendFactory())
        return json.dumps(
            {
                "schema_version": 1,
                "kind": "evaluation",
                "directory": str(run_directory),
                "state": report["state"],
                "requested": report["requested"],
                "status_counts": report["status_counts"],
            },
            sort_keys=True,
        ), 0 if report["state"] == "complete" else 7
    if arguments.command == "trace":
        from chronorag.adapters.json_traces import JsonTraceStore, dump_record

        directory = (
            arguments.trace_dir
            if arguments.trace_dir is not None
            else os.environ.get("CHRONORAG_TRACE_DIR", ".dist/traces")
        )
        if not directory.strip():
            raise ContractError("trace_dir must be a non-empty path")
        return dump_record(await JsonTraceStore(Path(directory)).read(arguments.query_id)), 0
    limits = ExecutionBudget(timeout_seconds=arguments.timeout)
    query = None
    generation_policy = None
    if arguments.command in {"retrieve", "ask"}:
        if arguments.command == "ask":
            from chronorag.evidence.contracts import EvidencePolicy

            generation_policy = GenerationPolicy(
                arguments.context_tokens, arguments.output_tokens, arguments.corrections
            )
            EvidencePolicy(functional_predicates=frozenset(arguments.functional_predicate))
        if not arguments.query.strip():
            raise ContractError("query must contain non-whitespace text")
        strategy = Strategy(arguments.strategy)
        limits = ExecutionBudget(
            timeout_seconds=arguments.timeout,
            max_calls=arguments.max_calls,
            max_candidates=arguments.max_candidates,
            max_tokens=arguments.max_tokens,
            max_retries=arguments.max_retries,
            max_nodes=arguments.max_nodes,
            max_concurrency=arguments.concurrency,
            max_depth=arguments.depth,
        )
        if arguments.step_timeout is not None:
            ExecutionBudget(timeout_seconds=arguments.step_timeout)
        if bool(arguments.from_entity) != bool(arguments.to_entity):
            raise ContractError("provide both --from-entity and --to-entity")
        if arguments.from_entity and strategy not in {
            Strategy.AUTO,
            Strategy.GRAPH,
            Strategy.TEMPORAL,
        }:
            raise ContractError("path endpoints require graph or temporal retrieval")
        if arguments.from_entity:
            validate_id(arguments.from_entity, "entity")
            validate_id(arguments.to_entity, "entity")
        if arguments.limit > 100:
            raise ContractError("retrieval limit cannot exceed 100")
        if strategy not in {Strategy.AUTO, Strategy.TEMPORAL} and (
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
        require_graph=query is None or query.strategy not in {Strategy.DENSE, Strategy.AUTO},
        trace_dir=getattr(arguments, "trace_dir", None),
    )
    application = factory(settings)
    budget = BudgetTracker(limits)
    try:
        if query is not None:
            if arguments.command == "ask":
                answer = await application.ask(
                    query,
                    budget,
                    depth=arguments.depth,
                    start=arguments.from_entity,
                    end=arguments.to_entity,
                    step_timeout=arguments.step_timeout,
                    allow_fallback=not arguments.no_fallback,
                    policy=generation_policy,
                    functional_predicates=tuple(arguments.functional_predicate),
                )
                return dump_answer(answer), 7 if answer.state is ResultState.PARTIAL else 0
            result = await application.retrieve(
                query,
                budget,
                depth=arguments.depth,
                start=arguments.from_entity,
                end=arguments.to_entity,
                step_timeout=arguments.step_timeout,
                allow_fallback=not arguments.no_fallback,
            )
            return dump_result(result), 7 if result.state is ResultState.PARTIAL else 0
        async with asyncio.timeout(budget.remaining_seconds):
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
