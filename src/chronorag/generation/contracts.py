"""Structured completion boundary and the version-1 answer result contract."""

import json
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Protocol

from chronorag.contracts.budgets import BudgetTracker, count
from chronorag.contracts.identity import stable_id, validate_collection
from chronorag.contracts.models import Answer, Diagnostic, Evidence, ResultState
from chronorag.contracts.temporal import utc, visible_at
from chronorag.errors import ContractError

MODEL_ID = "openai/gpt-oss-120b"
PROMPT_VERSION = "extractive:v1"
ABSTENTION_REASONS = frozenset(
    {
        "insufficient_evidence",
        "conflicting_evidence",
        "unsafe_evidence",
        "invalid_citation",
        "publication_changed",
        "untrusted_instructions",
    }
)


@dataclass(frozen=True, slots=True)
class GenerationPolicy:
    max_context_tokens: int = 1200
    max_output_tokens: int = 1024
    max_corrections: int = 1

    def __post_init__(self) -> None:
        count(self.max_context_tokens, "max_context_tokens", 1)
        count(self.max_output_tokens, "max_output_tokens", 1)
        count(self.max_corrections, "max_corrections")
        if self.max_output_tokens > 2048 or self.max_corrections > 2:
            raise ContractError("generation permits at most 2048 output tokens and two corrections")


@dataclass(frozen=True, slots=True)
class Completion:
    content: str
    prompt_tokens: int
    completion_tokens: int

    def __post_init__(self) -> None:
        if not isinstance(self.content, str) or len(self.content.encode("utf-8")) > 65_536:
            raise ContractError("completion content exceeds 64 KiB")
        count(self.prompt_tokens, "provider_prompt_tokens")
        count(self.completion_tokens, "provider_completion_tokens")


class CompletionProvider(Protocol):
    async def complete(
        self,
        *,
        system: str,
        user: str,
        schema: dict[str, Any],
        max_output_tokens: int,
        budget: BudgetTracker,
    ) -> Completion: ...


@dataclass(frozen=True, slots=True)
class AnswerResult:
    collection: str
    answer: Answer
    state: ResultState
    as_of: datetime
    known_at: datetime
    evidence: tuple[Evidence, ...] = ()
    diagnostics: tuple[Diagnostic, ...] = ()
    unknown_validity: bool = False

    def __post_init__(self) -> None:
        validate_collection(self.collection)
        object.__setattr__(self, "as_of", utc(self.as_of))
        object.__setattr__(self, "known_at", utc(self.known_at))
        if not isinstance(self.state, ResultState) or self.state not in {
            ResultState.COMPLETE,
            ResultState.PARTIAL,
        }:
            raise ContractError("answer state must be complete or partial")
        if not isinstance(self.evidence, tuple) or not isinstance(self.diagnostics, tuple):
            raise ContractError("answer arrays must be immutable")
        if type(self.unknown_validity) is not bool:
            raise ContractError("unknown_validity must be boolean")
        if len(self.evidence) > 100 or len({e.id for e in self.evidence}) != len(self.evidence):
            raise ContractError("invalid answer evidence identities or count")
        if any(e.source.collection != self.collection for e in self.evidence):
            raise ContractError("answer evidence escaped collection scope")
        if any(
            visible_at(
                e.validity,
                e.recorded_at,
                e.recorded_until,
                as_of=self.as_of,
                known_at=self.known_at,
            )
            is False
            for e in self.evidence
        ):
            raise ContractError("answer evidence is outside the declared time cutoffs")
        if not self.unknown_validity and any(e.validity.start is None for e in self.evidence):
            raise ContractError("undated answer evidence requires an explicit qualification")
        if set(self.answer.evidence_ids) != {e.id for e in self.evidence}:
            raise ContractError("answer citations must match supplied evidence")
        if not self.answer.abstained:
            lookup = {e.id: e for e in self.evidence}
            cited: set[str] = set()
            try:
                for line in self.answer.text.split("\n"):
                    encoded_quote, label = line.rsplit(" [", 1)
                    if (
                        not label.endswith("]")
                        or not label[:-1].isascii()
                        or not label[:-1].isdigit()
                    ):
                        raise ValueError
                    index = int(label[:-1])
                    if not 1 <= index <= len(self.answer.evidence_ids):
                        raise ValueError
                    identifier = self.answer.evidence_ids[index - 1]
                    quote = json.loads(encoded_quote)
                    if (
                        not isinstance(quote, str)
                        or not quote.strip()
                        or len(quote) > 2000
                        or quote not in lookup[identifier].text
                    ):
                        raise ValueError
                    cited.add(identifier)
            except (ValueError, TypeError, KeyError, UnicodeError, RecursionError) as error:
                raise ContractError(
                    "answer text must contain verified quotes and citation labels"
                ) from error
            if cited != set(self.answer.evidence_ids):
                raise ContractError("answer citation labels do not cover supplied evidence")
        for item in self.evidence:
            if item.path is not None:
                for assertion in item.path.assertion_ids:
                    if not any(
                        row.path == item.path
                        and row.id == stable_id("evidence", row.source.chunk_id, assertion)
                        for row in self.evidence
                    ):
                        raise ContractError("answer must retain complete path support")
        if self.answer.abstained and (
            self.evidence or self.answer.reason not in ABSTENTION_REASONS
        ):
            raise ContractError("abstention needs a safe reason and no citations")
        if self.state is ResultState.PARTIAL and not self.diagnostics:
            raise ContractError("partial answers need diagnostics")
        if self.state is ResultState.COMPLETE and self.diagnostics:
            raise ContractError("complete answers cannot hide failure diagnostics")
