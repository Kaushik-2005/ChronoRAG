"""Deterministic, domain-separated identifiers. Paths and external keys retain case."""

import hashlib
import json
import re
import unicodedata

from chronorag.errors import ContractError

_COLLECTION = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}\Z")


def normalized_text(value: str) -> str:
    """Normalize Unicode and line endings without trimming or changing case."""
    if not isinstance(value, str) or "\x00" in value:
        raise ContractError("text must be a string without NUL")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ContractError("text must contain valid Unicode scalar values") from exc
    return unicodedata.normalize("NFC", value.replace("\r\n", "\n").replace("\r", "\n"))


def required_text(value: str, field: str) -> None:
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise ContractError(f"{field} must be non-empty text without NUL")
    normalized_text(value)


def validate_collection(value: str) -> None:
    if not isinstance(value, str) or not _COLLECTION.fullmatch(value):
        raise ContractError("collection must match [a-z0-9][a-z0-9_-]{0,63}")


def stable_id(kind: str, *parts: str) -> str:
    """Hash a versioned JSON array, so separators within a component cannot collide."""
    if kind not in {"source", "revision", "chunk", "entity", "assertion", "evidence"}:
        raise ContractError("unknown identity kind")
    if not parts:
        raise ContractError("identity needs at least one component")
    for part in parts:
        required_text(part, "identity component")
    payload = json.dumps(
        [1, kind, *(normalized_text(part) for part in parts)],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return f"{kind}:v1:{hashlib.sha256(payload).hexdigest()}"


def validate_id(value: str, kind: str) -> None:
    if not isinstance(value, str) or not re.fullmatch(rf"{kind}:v1:[0-9a-f]{{64}}", value):
        raise ContractError(f"invalid {kind} identifier")


def source_id(collection: str, locator: str) -> str:
    validate_collection(collection)
    return stable_id("source", collection, locator)


def revision_id(source: str, upstream_revision: str, original: bytes) -> str:
    validate_id(source, "source")
    if not isinstance(original, bytes):
        raise ContractError("original must be bytes")
    return stable_id("revision", source, upstream_revision, hashlib.sha256(original).hexdigest())


def entity_id(collection: str, entity_type: str, external_key: str) -> str:
    """Use an authority-qualified external key; display names never define identity."""
    validate_collection(collection)
    return stable_id("entity", collection, entity_type, external_key)
