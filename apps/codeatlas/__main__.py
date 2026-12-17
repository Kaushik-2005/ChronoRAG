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
    for name in ("ingest", "query"):
        command = commands.add_parser(name, allow_abbrev=False)
        command.add_argument("--collection", required=True)
        command.add_argument("--ledger", required=True)
        command.add_argument("--catalog", required=True, type=Path)
        command.add_argument("--trace-dir", required=True)
        if name == "ingest":
            command.add_argument("--manifest", required=True, type=Path)
        else:
            command.add_argument("--from-resource", required=True)
            command.add_argument("--to-resource", required=True)
            command.add_argument("--as-of", type=parse_timestamp)
    try:
        args = parser.parse_args(argv)
        if args.command == "fixture":
            print(json.dumps({"schema_version": 1, "manifest": str(create(args.directory))}))
            return 0
        settings = load_settings(
            collection=args.collection,
            ledger=args.ledger,
            hydradb_uri=None,
            trace_dir=args.trace_dir,
            require_graph=True,
        )
        if args.command == "ingest":
            result = asyncio.run(
                ingest(load_manifest(args.manifest), settings, args.catalog.resolve())
            )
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
