"""Input validation and identities for retained, normalized source revisions."""

from collections.abc import Sequence
from hashlib import sha256
from pathlib import Path

from chronorag.contracts.identity import entity_id, normalized_text, stable_id
from chronorag.contracts.models import Assertion, Chunk, ExtractionResult, SourceDocument, SourceRef
from chronorag.contracts.temporal import Validity, timestamp
from chronorag.errors import ContractError

NORMALIZATION_VERSION = "nfc-lf:v1"


def read_document(path: Path, *, root: Path, collection: str, revision: str) -> SourceDocument:
    """Read one UTF-8 Markdown/text file below an explicitly selected corpus root."""
    selected = path.resolve(strict=True)
    corpus_root = root.resolve(strict=True)
    if not corpus_root.is_dir() or not selected.is_relative_to(corpus_root):
        raise ContractError("source is outside the corpus root")
    media_type = {".md": "text/markdown", ".txt": "text/plain"}.get(selected.suffix.lower())
    if media_type is None or not selected.is_file():
        raise ContractError("only Markdown and plain text files are supported")
    with selected.open("rb") as stream:
        original = stream.read(1_048_577)
    document = SourceDocument(collection, selected.as_uri(), revision, original, media_type)
    normalize(document)
    return document


def normalize(document: SourceDocument) -> str:
    if document.media_type not in {"text/markdown", "text/plain"}:
        raise ContractError("unsupported source media type")
    try:
        text = normalized_text(document.original.decode("utf-8", errors="strict"))
    except UnicodeError as error:
        raise ContractError("source is not valid UTF-8") from error
    if not text.strip():
        raise ContractError("source has no text")
    if len(text.encode("utf-8")) > 1_048_576:
        raise ContractError("normalized source exceeds 1 MiB limit")
    return text


def chunk_id(revision: str, version: str, start: int, end: int, text: str) -> str:
    return stable_id(
        "chunk", revision, version, str(start), str(end), sha256(text.encode()).hexdigest()
    )


def assertion_id(
    source: SourceRef,
    version: str,
    subject: str,
    predicate: str,
    object_id: str,
    validity: Validity,
) -> str:
    return stable_id(
        "assertion",
        source.collection,
        source.revision_id,
        source.chunk_id,
        version,
        subject,
        predicate,
        object_id,
        timestamp(validity.start) if validity.start else "unknown",
        timestamp(validity.end) if validity.end else "unknown",
        validity.original_expression or "unknown",
    )


def validate_extraction(result: ExtractionResult, chunks: Sequence[Chunk]) -> None:
    """Reject foreign provenance, unresolved endpoints and conflicting identities."""
    sources = {chunk.source for chunk in chunks}
    collections = {source.collection for source in sources}
    entities = {entity.id: entity for entity in result.entities}
    if len(entities) != len(result.entities) or len({a.id for a in result.assertions}) != len(
        result.assertions
    ):
        raise ContractError("extraction contains duplicate identities")
    if any(entity.collection not in collections for entity in result.entities):
        raise ContractError("extraction contains a foreign entity")
    if any(
        entity.id != entity_id(entity.collection, entity.type, entity.external_key)
        for entity in result.entities
    ):
        raise ContractError("entity identity does not match its external key")
    for assertion in result.assertions:
        validate_assertion(assertion, sources, set(entities))
    if any(warning.source not in sources for warning in result.warnings):
        raise ContractError("extraction warning has foreign provenance")


def validate_assertion(assertion: Assertion, sources: set[SourceRef], entities: set[str]) -> None:
    if not set(assertion.sources) <= sources:
        raise ContractError("assertion has foreign provenance")
    if assertion.subject_id not in entities or assertion.object_id not in entities:
        raise ContractError("assertion endpoint is missing")
