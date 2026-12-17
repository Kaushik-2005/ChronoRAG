"""Read selected blobs from immutable local Git commits without checking out code."""

import asyncio
import os
import re
from pathlib import Path, PurePosixPath

from chronorag.errors import ChronoRAGError, ContractError, ErrorCode


async def git(repository: Path, *arguments: str, ceiling: int = 1_048_576) -> bytes:
    environment = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    environment.update(GIT_NO_REPLACE_OBJECTS="1", GIT_TERMINAL_PROMPT="0", GIT_CONFIG_NOSYSTEM="1")
    async with asyncio.timeout(12):
        process = await asyncio.create_subprocess_exec(
            "git",
            "--no-pager",
            "--no-replace-objects",
            "-C",
            str(repository),
            *arguments,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            env=environment,
        )
        try:
            async with asyncio.timeout(10):
                assert process.stdout is not None
                try:
                    await process.stdout.readexactly(ceiling + 1)
                except asyncio.IncompleteReadError as finished:
                    result = finished.partial
                else:
                    raise ContractError("Git output exceeds the configured bound")
                await process.wait()
        except BaseException:
            if process.returncode is None:
                process.kill()
                await process.wait()
            raise
        if process.returncode:
            raise ChronoRAGError(ErrorCode.NOT_FOUND, "Git object or repository is unavailable")
        return result


async def snapshot(repository: Path, commit: str, paths: tuple[str, ...]) -> dict[str, bytes]:
    if re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", commit) is None:
        raise ContractError("CodeAtlas requires a full lowercase commit object ID")
    if not 1 <= len(paths) <= 32 or len(set(paths)) != len(paths):
        raise ContractError("select one through 32 distinct paths")
    for path in paths:
        value = PurePosixPath(path)
        if (
            not path
            or len(path) > 256
            or value.is_absolute()
            or ".." in value.parts
            or "\\" in path
            or ":" in path
            or "\x00" in path
        ):
            raise ContractError("invalid repository-relative path")
    resolved = (
        (await git(repository, "rev-parse", "--verify", "--end-of-options", commit + "^{commit}"))
        .decode()
        .strip()
    )
    if resolved != commit:
        raise ContractError("commit did not resolve to its pinned object ID")
    listing = await git(repository, "ls-tree", "-r", "-z", "--full-tree", commit, ceiling=2_097_152)
    entries = {}
    for record in listing.split(b"\x00"):
        if record:
            header, name = record.split(b"\t", 1)
            mode, kind, raw_oid = header.split()
            entries[name.decode("utf-8", errors="strict")] = (mode, kind, raw_oid.decode())
    result = {}
    for path in paths:
        if path not in entries:
            continue  # Removed paths are reconciled against the preceding selected snapshot.
        mode, kind, oid = entries[path]
        if mode not in {b"100644", b"100755"} or kind != b"blob":
            raise ContractError("symlinks and submodules cannot be indexed as source text")
        size = int(await git(repository, "cat-file", "-s", oid, ceiling=32))
        if size > 8192:
            raise ContractError("CodeAtlas demo files must not exceed 8 KiB")
        result[path] = await git(repository, "cat-file", "blob", oid, ceiling=8192)
    if sum(map(len, result.values())) > 131072:
        raise ContractError("selected snapshot exceeds 128 KiB")
    return result
