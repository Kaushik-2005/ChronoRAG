"""Atomic local trace files, identified by a hash rather than a caller-supplied path."""

import asyncio
import json
import os
import tempfile
from hashlib import sha256
from pathlib import Path

from chronorag.contracts.identity import required_text
from chronorag.errors import ChronoRAGError, ContractError, ErrorCode
from chronorag.observability.answers import AnswerTrace, dump_answer_trace, load_answer_trace
from chronorag.observability.traces import ExecutionTrace, dump_trace, load_trace


def dump_record(trace: ExecutionTrace | AnswerTrace) -> str:
    return dump_answer_trace(trace) if isinstance(trace, AnswerTrace) else dump_trace(trace)


def load_record(encoded: str) -> ExecutionTrace | AnswerTrace:
    try:
        if len(encoded.encode("utf-8")) > 1_048_576:
            raise ContractError("execution trace exceeds 1 MiB")
        data = json.loads(encoded)
        if isinstance(data, dict) and data.get("kind") == "answer_trace":
            return load_answer_trace(encoded)
        return load_trace(encoded)
    except ContractError:
        raise
    except (ValueError, TypeError, UnicodeError, RecursionError) as error:
        raise ContractError("invalid trace record") from error


class JsonTraceStore:
    def __init__(self, directory: Path) -> None:
        self.directory = directory.resolve()

    def _path(self, query_id: str) -> Path:
        required_text(query_id, "query_id")
        if len(query_id.encode("utf-8")) > 256:
            raise ContractError("trace query id exceeds 256 bytes")
        return self.directory / f"{sha256(query_id.encode('utf-8')).hexdigest()}.json"

    async def write(self, trace: ExecutionTrace | AnswerTrace, *, initial: bool = False) -> None:
        payload, path = dump_record(trace), self._path(trace.query_id)

        def write() -> None:
            self.directory.mkdir(parents=True, exist_ok=True)
            if initial:
                try:
                    with path.open("x", encoding="utf-8") as stream:
                        stream.write(payload)
                except FileExistsError as error:
                    raise ChronoRAGError(
                        ErrorCode.CONFLICT, "query id already has a trace"
                    ) from error
                return
            temporary: Path | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="w", encoding="utf-8", dir=self.directory, prefix=".trace-", delete=False
                ) as stream:
                    temporary = Path(stream.name)
                    stream.write(payload)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary, path)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)

        task = asyncio.create_task(asyncio.to_thread(write))
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError as cancelled:
            try:
                await task
            finally:
                raise cancelled
        except OSError as error:
            raise ChronoRAGError(ErrorCode.BACKEND_FAILURE, "trace write failed") from error

    async def read(self, query_id: str) -> ExecutionTrace | AnswerTrace:
        path = self._path(query_id)

        def read() -> ExecutionTrace | AnswerTrace:
            try:
                with path.open("rb") as stream:
                    encoded = stream.read(1_048_577).decode("utf-8")
            except FileNotFoundError as error:
                raise ChronoRAGError(
                    ErrorCode.NOT_FOUND, "execution trace does not exist"
                ) from error
            except UnicodeError as error:
                raise ContractError("invalid execution trace encoding") from error
            trace = load_record(encoded)
            if trace.query_id != query_id:
                raise ChronoRAGError(ErrorCode.CONFLICT, "trace query id does not match")
            return trace

        try:
            return await asyncio.to_thread(read)
        except OSError as error:
            raise ChronoRAGError(ErrorCode.BACKEND_FAILURE, "trace read failed") from error
