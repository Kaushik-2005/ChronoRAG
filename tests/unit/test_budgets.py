import unittest
from dataclasses import replace

from chronorag.contracts.budgets import BudgetTracker, ExecutionBudget, Usage
from chronorag.errors import BudgetExceeded, ContractError


class BudgetTests(unittest.TestCase):
    def test_exact_limit_and_no_mutation_on_rejection(self) -> None:
        tracker = BudgetTracker(ExecutionBudget(max_calls=1, max_tokens=10))
        tracker.reserve(Usage(calls=1, tokens=10))
        with self.assertRaises(BudgetExceeded):
            tracker.reserve(Usage(candidates=2, tokens=1))
        self.assertEqual(tracker.usage, Usage(calls=1, tokens=10))

    def test_every_counted_resource(self) -> None:
        for name in ("calls", "candidates", "tokens", "retries", "nodes"):
            with self.subTest(name=name):
                limits = replace(ExecutionBudget(), **{f"max_{name}": 1})
                tracker = BudgetTracker(limits)
                tracker.reserve(Usage(**{name: 1}))
                with self.assertRaises(BudgetExceeded) as error:
                    tracker.reserve(Usage(**{name: 1}))
                self.assertEqual(error.exception.resource, name)

    def test_one_deadline_survives_multiple_reservations(self) -> None:
        now = [10.0]
        tracker = BudgetTracker(ExecutionBudget(timeout_seconds=2), clock=lambda: now[0])
        now[0] = 11
        tracker.reserve(Usage(calls=1))
        self.assertEqual(tracker.remaining_seconds, 1)
        now[0] = 12
        with self.assertRaises(BudgetExceeded) as error:
            tracker.reserve(Usage())
        self.assertEqual(error.exception.resource, "deadline")
        self.assertEqual(tracker.usage.calls, 1)

    def test_invalid_numbers(self) -> None:
        for timeout in (0, -1, float("nan"), float("inf"), True):
            with self.subTest(timeout=timeout), self.assertRaises(ContractError):
                ExecutionBudget(timeout_seconds=timeout)
        with self.assertRaises(ContractError):
            Usage(tokens=-1)
        with self.assertRaises(ContractError):
            ExecutionBudget(max_calls=True)
