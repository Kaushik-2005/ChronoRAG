"""Stable application error categories; adapters retain the cause with exception chaining."""

from enum import StrEnum


class ErrorCode(StrEnum):
    INVALID_INPUT = "invalid_input"
    NOT_FOUND = "not_found"
    CONFLICT = "conflict"
    UNSUPPORTED = "unsupported"
    TIMEOUT = "timeout"
    BACKEND_FAILURE = "backend_failure"
    PARTIAL_WRITE = "partial_write"
    BUDGET_EXHAUSTED = "budget_exhausted"


class ChronoRAGError(Exception):
    """A safe message plus stable code; private backend text belongs only in the cause."""

    def __init__(self, code: ErrorCode, message: str) -> None:
        self.code = code
        super().__init__(message)


class ContractError(ChronoRAGError, ValueError):
    """An invalid public contract value."""

    def __init__(self, message: str) -> None:
        super().__init__(ErrorCode.INVALID_INPUT, message)


class BudgetExceeded(ChronoRAGError):
    """A reservation would exceed the remaining query budget."""

    def __init__(self, resource: str) -> None:
        self.resource = resource
        super().__init__(ErrorCode.BUDGET_EXHAUSTED, f"budget exhausted: {resource}")
