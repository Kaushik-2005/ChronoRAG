"""Local CLI demonstration; JSON on stdout and safe diagnostics on stderr."""

import argparse
import asyncio
import json
import sys
from pathlib import Path

from chronorag.cli import EXIT_CODES
from chronorag.config import load_settings
from chronorag.contracts.temporal import parse_timestamp
from chronorag.errors import ChronoRAGError, ContractError, ErrorCode

from .application import ingest, load_manifest, question
from .fixture import create


def main(argv: list[str] | None = None) -> int:
    public: ChronoRAGError
    parser = argparse.ArgumentParser(prog="codeatlas", allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    fixture = commands.add_parser("fixture", allow_abbrev=False)
    fixture.add_argument("directory", type=Path)
    for name in ("answer-check", "answer-run", "answer-review"):
        command = commands.add_parser(name, allow_abbrev=False)
        command.add_argument("--config", required=True, type=Path)
        command.add_argument("--root", type=Path, default=Path.cwd())
        if name == "answer-run":
            command.add_argument("--output", required=True, type=Path)
        if name == "answer-review":
            command.add_argument("--run", required=True, type=Path)
            command.add_argument("--reviews", required=True, type=Path)
    for name in ("scope-check", "extraction-check"):
        check = commands.add_parser(name, allow_abbrev=False)
        check.add_argument("--config", required=True, type=Path)
        check.add_argument("--model-cache", type=Path, default=Path(".dist/models"))
        if name == "extraction-check":
            check.add_argument("--protocol", required=True, type=Path)
    for name in ("ingest", "ingest-scope", "query"):
        command = commands.add_parser(name, allow_abbrev=False)
        command.add_argument("--collection", required=True)
        command.add_argument("--ledger", required=True)
        command.add_argument("--catalog", required=True, type=Path)
        command.add_argument("--trace-dir", required=True)
        if name == "ingest":
            command.add_argument("--manifest", required=True, type=Path)
        elif name == "ingest-scope":
            command.add_argument("--config", required=True, type=Path)
            command.add_argument("--model-cache")
        else:
            command.add_argument("--from-resource", required=True)
            command.add_argument("--to-resource", required=True)
            command.add_argument("--as-of", type=parse_timestamp)
    try:
        args = parser.parse_args(argv)
        if args.command == "fixture":
            print(json.dumps({"schema_version": 1, "manifest": str(create(args.directory))}))
            return 0
        if args.command in {"answer-check", "answer-run", "answer-review"}:
            from .answer_config import load
            from .answer_runs import check as answer_check
            from .answer_runs import review, run

            if args.command == "answer-check":
                report = answer_check(args.config, args.root)
            elif args.command == "answer-run":
                report = asyncio.run(run(load(args.config, args.root), args.output.resolve()))
            else:
                report = review(load(args.config, args.root), args.run.resolve(), args.reviews)
            print(json.dumps(report, sort_keys=True))
            if report.get("state") == "cancelled":
                return 130
            return (
                7
                if report.get("state") in {"batch_deadline", "stopped_after_error", "cancelled"}
                else 0
            )
        if args.command in {"scope-check", "extraction-check"}:
            from .scope_ingestion import plan_summary, preflight

            plan = asyncio.run(preflight(args.config, args.model_cache))
            if args.command == "extraction-check":
                from .assessment import assess
                from .scope import read_json, sha256

                protocol = read_json(args.protocol)
                if (
                    protocol.get("kind") != "codeatlas_extraction_protocol"
                    or protocol.get("state") != "frozen_before_quality_measurement"
                    or sha256(
                        json.dumps(
                            read_json(args.config), sort_keys=True, separators=(",", ":")
                        ).encode()
                    )
                    != protocol["ingestion_config_sha256"]
                ):
                    raise ContractError(
                        "extraction protocol or ingestion config fingerprint differs"
                    )
                report = assess(
                    plan,
                    args.protocol.resolve().parent / protocol["labels_path"],
                    expected_sha256=protocol["labels_sha256"],
                )
            else:
                report = plan_summary(plan)
            print(json.dumps(report, sort_keys=True))
            return 0
        settings = load_settings(
            collection=args.collection,
            ledger=args.ledger,
            hydradb_uri=None,
            trace_dir=args.trace_dir,
            require_graph=True,
            model_cache=args.model_cache if args.command == "ingest-scope" else None,
        )
        if args.command == "ingest":
            result = asyncio.run(
                ingest(load_manifest(args.manifest), settings, args.catalog.resolve())
            )
        elif args.command == "ingest-scope":
            from .scope_ingestion import preflight, publish

            async def scoped() -> dict[str, object]:
                plan = await preflight(args.config, settings.model_cache)
                return await publish(plan, settings, args.catalog.resolve())

            result = asyncio.run(scoped())
        else:
            result = asyncio.run(
                question(
                    settings,
                    args.catalog.resolve(),
                    args.from_resource,
                    args.to_resource,
                    args.as_of,
                )
            )
        print(json.dumps(result, sort_keys=True))
        return 7 if result.get("state") == "partial" else 0
    except SystemExit as error:
        return int(error.code or 0)
    except (KeyboardInterrupt, asyncio.CancelledError):
        return 130
    except TimeoutError:
        public = ChronoRAGError(ErrorCode.TIMEOUT, "CodeAtlas operation timed out")
    except (OSError, ValueError, KeyError, TypeError) as error:
        public = (
            error
            if isinstance(error, ChronoRAGError)
            else ContractError("CodeAtlas input or local resource is unavailable")
        )
    except ChronoRAGError as error:
        public = error
    print(
        json.dumps(
            {
                "schema_version": 1,
                "kind": "error",
                "code": public.code.value,
                "message": str(public),
            }
        ),
        file=sys.stderr,
    )
    return EXIT_CODES[public.code]


if __name__ == "__main__":
    raise SystemExit(main())
