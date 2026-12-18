"""Validate pinned local originals and derive bounded, reversible input spans."""

import hashlib
import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any

from chronorag.contracts.identity import normalized_text
from chronorag.contracts.temporal import parse_timestamp
from chronorag.errors import ChronoRAGError, ContractError, ErrorCode

from .analysis import Analysis, Observation, analyze

POLICY = "codeatlas:commit-exact-lines:minilm256:selfgraph512-64:v2"
TOKENIZER_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
TOKENIZER_SHA256 = "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"


def sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def source_lines(text: str) -> list[str]:
    """Match Python's LF/CRLF/CR lines, preserving exact original separators."""
    return [line for line in re.findall(r"[^\r\n]*(?:\r\n|\r|\n|$)", text) if line]


def read_bytes(path: Path, maximum: int) -> bytes:
    with path.open("rb") as stream:
        raw = stream.read(maximum + 1)
    if len(raw) > maximum:
        raise ContractError("CodeAtlas local input exceeds its byte limit")
    return raw


def read_json(path: Path) -> dict[str, Any]:
    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ContractError("duplicate CodeAtlas JSON field")
            result[key] = value
        return result

    value = json.loads(read_bytes(path, 65536), object_pairs_hook=unique)
    if not isinstance(value, dict):
        raise ContractError("CodeAtlas metadata must be an object")
    return value


def selected_path(root: Path, commit: str, name: str) -> Path:
    value = PurePosixPath(name)
    if (
        not name
        or len(name) > 256
        or value.is_absolute()
        or ".." in value.parts
        or "\\" in name
        or ":" in name
        or "\x00" in name
        or str(value) != name
    ):
        raise ContractError("invalid pinned source path")
    path = root / commit / name
    if not path.resolve().is_relative_to(root.resolve()) or path.is_symlink():
        raise ContractError("pinned source escapes its selected root")
    return path


class ModelTokenCounter:
    """Use the already cached pinned tokenizer; no weights, inference or downloads."""

    def __init__(self, cache: Path) -> None:
        path = (
            cache
            / "models--sentence-transformers--all-MiniLM-L6-v2"
            / "snapshots"
            / TOKENIZER_REVISION
            / "tokenizer.json"
        )
        try:
            raw = read_bytes(path, 2_097_152)
        except OSError as error:
            raise ChronoRAGError(
                ErrorCode.NOT_FOUND, "pinned local tokenizer is unavailable"
            ) from error
        if sha256(raw) != TOKENIZER_SHA256:
            raise ContractError("pinned tokenizer fingerprint mismatch")
        try:
            from tokenizers import Tokenizer
        except ImportError as error:
            raise ChronoRAGError(
                ErrorCode.UNSUPPORTED, "install the dense project extra"
            ) from error
        self.tokenizer = Tokenizer.from_str(raw.decode("utf-8"))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()

    def __call__(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=True).ids)


def canonical_parts(text: str) -> tuple[str, ...]:
    from importlib.util import find_spec

    if find_spec("tiktoken") is not None:
        raise ChronoRAGError(
            ErrorCode.UNSUPPORTED, "the approved chunking policy excludes tiktoken"
        )
    try:
        from selfgraph.extraction import chunk_text
    except ImportError as error:
        raise ChronoRAGError(ErrorCode.UNSUPPORTED, "install the hydradb project extra") from error
    return tuple(chunk.text for chunk in chunk_text(text, max_tokens=512, overlap_tokens=64))


@dataclass(frozen=True)
class Original:
    commit: str
    path: str
    raw: bytes
    start: datetime
    until: datetime | None
    first_line: int
    last_line: int
    compliance: bool
    analysis: Analysis


@dataclass(frozen=True)
class Passage:
    original: Original
    slot: int
    first_line: int
    last_line: int
    start_char: int
    end_char: int
    start_byte: int
    end_byte: int
    raw: bytes
    observations: tuple[Observation, ...]

    def locator(self, repository_id: str) -> str:
        return (
            f"codeatlas:{repository_id}:{self.original.path}:"
            f"{self.original.commit}:passage:{self.slot}"
        )

    def provenance(self) -> dict[str, Any]:
        return {
            "commit": self.original.commit,
            "path": self.original.path,
            "original_sha256": sha256(self.original.raw),
            "span_sha256": sha256(self.raw),
            "first_line": self.first_line,
            "last_line": self.last_line,
            "start_char": self.start_char,
            "end_char": self.end_char,
            "start_byte": self.start_byte,
            "end_byte": self.end_byte,
            "slot": self.slot,
            "policy": POLICY,
            "coordinate_policy": (
                "exact original enclosing input; canonical subspans use "
                "normalized code-point coordinates"
            ),
        }


@dataclass(frozen=True)
class ScopePlan:
    repository_id: str
    scope_sha256: str
    originals: tuple[Original, ...]
    passages: tuple[Passage, ...]
    repository_url: str


def derive(
    original: Original,
    count_tokens: Callable[[str], int],
    split: Callable[[str], tuple[str, ...]] = canonical_parts,
) -> tuple[Passage, ...]:
    if original.compliance:
        return ()
    text = original.raw.decode("utf-8")
    lines = source_lines(text)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    start, stop = original.first_line - 1, original.last_line
    result: list[Passage] = []
    while start < stop:
        accepted = None
        for end in range(start + 1, stop + 1):
            candidate = text[offsets[start] : offsets[end]]
            normalized = normalized_text(candidate)
            if not normalized.strip():
                continue
            if len(candidate.encode("utf-8")) > 8192 or count_tokens(normalized) > 256:
                break
            if any(o.start_line <= end < o.end_line for o in original.analysis.observations):
                continue  # Do not split an import observation across derived inputs.
            chunks = split(normalized)
            if len(chunks) != 1 or count_tokens(chunks[0]) > 256:
                break
            accepted = end
        if accepted is None:
            raise ContractError("a source line or observation cannot fit the approved input bounds")
        # Retain trailing whitespace in the enclosing original span as well.
        if not text[offsets[accepted] : offsets[stop]].strip():
            accepted = stop
        first_char, last_char = offsets[start], offsets[accepted]
        raw = text[first_char:last_char].encode("utf-8")
        if len(raw) > 8192 or count_tokens(normalized_text(raw.decode())) > 256:
            raise ContractError("derived input exceeds its approved bounds")
        facts = tuple(
            o
            for o in original.analysis.observations
            if start < o.start_line and o.end_line <= accepted
        )
        result.append(
            Passage(
                original,
                len(result),
                start + 1,
                accepted,
                first_char,
                last_char,
                len(text[:first_char].encode()),
                len(text[:last_char].encode()),
                raw,
                facts,
            )
        )
        start = accepted
    if {o for passage in result for o in passage.observations} != set(
        original.analysis.observations
    ):
        raise ContractError("an observation lacks a reversible derived source")
    selected = "".join(lines[original.first_line - 1 : original.last_line]).encode()
    if b"".join(p.raw for p in result) != selected:
        raise ContractError("derived inputs do not preserve all selected bytes")
    return tuple(result)


def prepare(
    config_path: Path,
    count_tokens: Callable[[str], int],
    split: Callable[[str], tuple[str, ...]] = canonical_parts,
) -> ScopePlan:
    try:
        config = read_json(config_path)
        if (
            set(config)
            != {
                "schema_version",
                "scope_path",
                "scope_sha256",
                "scope_fingerprint_policy",
                "sources_path",
                "revisions",
            }
            or config["schema_version"] != 1
            or type(config["schema_version"]) is not int
            or config["scope_fingerprint_policy"] != "canonical-json-v1"
        ):
            raise ContractError("invalid pinned-ingestion configuration")
        root = config_path.resolve().parent
        scope = read_json(root / config["scope_path"])
        scope_hash = sha256(json.dumps(scope, sort_keys=True, separators=(",", ":")).encode())
        if scope_hash != config["scope_sha256"] or scope.get("status") != "scope_approved":
            raise ContractError("approved scope fingerprint or status mismatch")
        rid = scope["repository_id"]
        if not isinstance(rid, str) or re.fullmatch(r"[a-z0-9_-]{1,48}", rid) is None:
            raise ContractError("invalid scoped repository identity")
        repository_url = scope["repository"]
        if (
            not isinstance(repository_url, str)
            or re.fullmatch(r"https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository_url)
            is None
        ):
            raise ContractError("scope requires an explicit GitHub repository URL")
        snapshots = scope["snapshots"]
        revisions = config["revisions"]
        if not 1 <= len(snapshots) == len(revisions) <= 4:
            raise ContractError("select one through four pinned snapshots")
        dates = [parse_timestamp(r["valid_from"]) for r in revisions]
        if any(a >= b for a, b in zip(dates, dates[1:], strict=False)):
            raise ContractError("snapshot validity starts must increase")
        originals: list[Original] = []
        passages: list[Passage] = []
        seen_commits = set()
        for index, snapshot in enumerate(snapshots):
            commit = snapshot["commit"]
            if re.fullmatch(r"[0-9a-f]{40}", commit) is None or commit in seen_commits:
                raise ContractError("full distinct commit pins required")
            seen_commits.add(commit)
            if (
                set(revisions[index]) != {"commit", "valid_from"}
                or revisions[index]["commit"] != commit
            ):
                raise ContractError("snapshot selection differs from the approved scope")
            entries = snapshot["files"]
            files = {f["path"] for f in entries}
            if not 1 <= len(files) == len(entries) <= 32:
                raise ContractError("select one through 32 distinct files")
            total, current = 0, 0
            for entry in entries:
                path = entry["path"]
                raw = read_bytes(selected_path(root / config["sources_path"], commit, path), 65536)
                if len(raw) != entry["bytes"] or sha256(raw) != entry["sha256"]:
                    raise ContractError("pinned original fingerprint mismatch")
                blob = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\x00" + raw).hexdigest()
                if blob != entry["git_blob_sha1"]:
                    raise ContractError("pinned Git blob identity mismatch")
                text = raw.decode("utf-8", errors="strict")
                if not text.strip() or "\x00" in text:
                    raise ContractError("pinned original contains invalid source text")
                if entry["role"] not in {"candidate-retrieval-source", "compliance-only"}:
                    raise ContractError("unsupported approved source role")
                lines = source_lines(text)
                selection = entry.get("selected_span")
                first, last = (
                    (selection["start_line"], selection["end_line"])
                    if selection
                    else (1, len(lines))
                )
                if (
                    type(first) is not int
                    or type(last) is not int
                    or not 1 <= first <= last <= len(lines)
                ):
                    raise ContractError("invalid approved source selection")
                if (
                    selection
                    and sha256("".join(lines[first - 1 : last]).encode()) != selection["sha256"]
                ):
                    raise ContractError("approved selected-span fingerprint mismatch")
                original = Original(
                    commit,
                    path,
                    raw,
                    dates[index],
                    dates[index + 1] if index + 1 < len(dates) else None,
                    first,
                    last,
                    entry["role"] == "compliance-only",
                    analyze(path, text, files),
                )
                originals.append(original)
                derived = derive(original, count_tokens, split)
                passages.extend(derived)
                current += len(derived)
                total += len(raw)
            if total > 131072 or current > 128:
                raise ContractError("snapshot exceeds 128 KiB or 128 current dense points")
        if len(originals) > 96 or len(passages) > 96:
            raise ContractError("scope exceeds 96 original or derived retained revisions")
        return ScopePlan(rid, scope_hash, tuple(originals), tuple(passages), repository_url)
    except ChronoRAGError:
        raise
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError) as error:
        raise ContractError(
            "pinned source configuration or local originals are unavailable"
        ) from error
