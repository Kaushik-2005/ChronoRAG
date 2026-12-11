import unittest
from datetime import UTC, datetime, timedelta, timezone

from chronorag.contracts.temporal import Validity, parse_timestamp, timestamp, visible_at
from chronorag.errors import ContractError


class TemporalTests(unittest.TestCase):
    def setUp(self) -> None:
        self.start = datetime(2026, 1, 1, tzinfo=UTC)
        self.end = self.start + timedelta(days=1)

    def test_half_open_boundaries(self) -> None:
        interval = Validity(self.start, self.end)
        self.assertFalse(interval.contains(self.start - timedelta(microseconds=1)))
        self.assertTrue(interval.contains(self.start))
        self.assertTrue(interval.contains(self.end - timedelta(microseconds=1)))
        self.assertFalse(interval.contains(self.end))

    def test_offsets_and_precision_round_trip(self) -> None:
        value = datetime(2026, 1, 1, 5, 30, 0, 123456, tzinfo=timezone(timedelta(hours=5.5)))
        self.assertEqual(timestamp(value), "2026-01-01T00:00:00.123456Z")
        self.assertEqual(parse_timestamp(timestamp(value)), value)

    def test_unknown_validity_is_not_ingestion_time(self) -> None:
        self.assertIsNone(Validity().contains(self.start))
        self.assertFalse(Validity(end=self.end).contains(self.end))

    def test_invalid_intervals_and_naive_times(self) -> None:
        for end in (self.start, self.start - timedelta(seconds=1)):
            with self.assertRaises(ContractError):
                Validity(self.start, end)
        for text in ("2026-01-01", "2026-01-01T00:00:00", "7d", "bad"):
            with self.subTest(text=text), self.assertRaises(ContractError):
                parse_timestamp(text)

    def test_late_correction_has_separate_recorded_cutoff(self) -> None:
        learned = self.start + timedelta(days=3)
        args = (Validity(self.start), learned, None)
        self.assertFalse(visible_at(*args, as_of=self.end, known_at=self.end))
        self.assertTrue(visible_at(*args, as_of=self.end, known_at=learned))

    def test_recorded_interval_is_also_half_open(self) -> None:
        self.assertTrue(
            visible_at(
                Validity(self.start), self.start, self.end, as_of=self.start, known_at=self.start
            )
        )
        self.assertFalse(
            visible_at(
                Validity(self.start), self.start, self.end, as_of=self.start, known_at=self.end
            )
        )
