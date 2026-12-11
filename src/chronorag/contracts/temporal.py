"""UTC, microsecond precision, half-open validity and recorded-time selection."""

from dataclasses import dataclass
from datetime import UTC, datetime

from chronorag.errors import ContractError


def utc(value: datetime) -> datetime:
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise ContractError("timestamp must be timezone-aware")
    try:
        return value.astimezone(UTC)
    except (ValueError, OverflowError) as exc:
        raise ContractError("timestamp is outside the supported UTC range") from exc


def timestamp(value: datetime) -> str:
    return utc(value).isoformat(timespec="microseconds").replace("+00:00", "Z")


def parse_timestamp(value: str) -> datetime:
    """Wire timestamps require a date, time, and explicit offset. No relative dates."""
    if not isinstance(value, str) or "T" not in value:
        raise ContractError("timestamp must include date, time and offset")
    try:
        return utc(datetime.fromisoformat(value))
    except ValueError as exc:
        raise ContractError("invalid timestamp") from exc


@dataclass(frozen=True, slots=True)
class Validity:
    """None start means unknown, while None end means no known end."""

    start: datetime | None = None
    end: datetime | None = None
    original_expression: str | None = None

    def __post_init__(self) -> None:
        for name in ("start", "end"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, utc(value))
        if self.start is not None and self.end is not None and self.end <= self.start:
            raise ContractError("validity end must be later than start")
        if self.original_expression is not None and not isinstance(self.original_expression, str):
            raise ContractError("original_expression must be text")

    def contains(self, instant: datetime) -> bool | None:
        """Return unknown rather than assert validity when the start is unknown."""
        point = utc(instant)
        if self.end is not None and point >= self.end:
            return False
        if self.start is None:
            return None
        return point >= self.start


@dataclass(frozen=True, slots=True)
class TemporalQuery:
    as_of: datetime | None = None
    known_at: datetime | None = None

    def __post_init__(self) -> None:
        for name in ("as_of", "known_at"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, utc(value))


def visible_at(
    validity: Validity,
    recorded_at: datetime,
    recorded_until: datetime | None,
    *,
    as_of: datetime,
    known_at: datetime,
) -> bool | None:
    """Select one immutable assertion version, without choosing a winner among conflicts."""
    start = utc(recorded_at)
    end = utc(recorded_until) if recorded_until is not None else None
    if end is not None and end <= start:
        raise ContractError("recorded interval must be non-empty")
    known = utc(known_at)
    if known < start or (end is not None and known >= end):
        return False
    return validity.contains(as_of)
