import json
import unittest
from dataclasses import replace
from datetime import UTC, datetime

from chronorag.contracts.identity import entity_id, revision_id, source_id, stable_id
from chronorag.contracts.models import (
    Answer,
    Assertion,
    Diagnostic,
    Evidence,
    IngestionReceipt,
    Path,
    ResultState,
    RetrievalResult,
    SourceRef,
    SourceRevision,
    StoreWrite,
    Strategy,
    WriteState,
)
from chronorag.contracts.serialization import dump_result, load_result
from chronorag.contracts.temporal import Validity
from chronorag.errors import ContractError, ErrorCode


class RecordTests(unittest.TestCase):
    def setUp(self) -> None:
        self.now = datetime(2026, 1, 1, tzinfo=UTC)
        source = source_id("demo", "notes.md")
        revision = revision_id(source, "git:1", b"Original")
        self.ref = SourceRef("demo", source, revision, stable_id("chunk", revision, "0:8"))
        self.entities = (entity_id("demo", "Person", "hr:1"), entity_id("demo", "Org", "crm:1"))
        self.assertion = stable_id("assertion", revision, "extract:v1", "claim:1")
        self.evidence = Evidence(
            stable_id("evidence", self.ref.chunk_id, self.assertion),
            self.ref,
            "Original",
            Strategy.GRAPH,
            1,
            Validity(self.now),
            self.now,
            path=Path(self.entities, (self.assertion,)),
        )

    def test_wire_round_trip_and_stable_encoding(self) -> None:
        result = RetrievalResult("q1", "demo", ResultState.COMPLETE, (self.evidence,))
        encoded = dump_result(result)
        self.assertEqual(load_result(encoded), result)
        self.assertEqual(dump_result(load_result(encoded)), encoded)
        self.assertIn('"schema_version":1', encoded)

    def test_empty_and_degraded_are_distinct(self) -> None:
        empty = RetrievalResult("q1", "demo", ResultState.EMPTY)
        issue = Diagnostic(ErrorCode.TIMEOUT, "graph")
        partial = RetrievalResult("q1", "demo", ResultState.PARTIAL, diagnostics=(issue,))
        self.assertEqual(load_result(dump_result(empty)), empty)
        self.assertEqual(load_result(dump_result(partial)), partial)
        with self.assertRaises(ContractError):
            RetrievalResult("q1", "demo", ResultState.EMPTY, diagnostics=(issue,))

    def test_reject_invalid_wire_inputs(self) -> None:
        payload = json.loads(dump_result(RetrievalResult("q1", "demo", ResultState.EMPTY)))
        for change in (
            {"schema_version": 2},
            {"schema_version": True},
            {"unexpected": 1},
            {"evidence": {}},
            {"state": "backend_failure"},
        ):
            with self.subTest(change=change), self.assertRaises(ContractError):
                load_result(json.dumps(payload | change))
        for text in ('{"schema_version":1,"schema_version":1}', "[]", "NaN", "{"):
            with self.subTest(text=text), self.assertRaises(ContractError):
                load_result(text)

    def test_wire_rejects_bad_nested_values(self) -> None:
        payload = json.loads(
            dump_result(RetrievalResult("q1", "demo", ResultState.COMPLETE, (self.evidence,)))
        )
        for field, value in (
            ("rank", True),
            ("score", float("inf")),
            ("strategy", "auto"),
            ("recorded_at", "2026-01-01T00:00:00"),
        ):
            candidate = json.loads(json.dumps(payload))
            candidate["evidence"][0][field] = value
            with self.subTest(field=field), self.assertRaises(ContractError):
                load_result(json.dumps(candidate))

    def test_cross_collection_and_duplicate_evidence_rejected(self) -> None:
        with self.assertRaises(ContractError):
            RetrievalResult("q1", "other", ResultState.COMPLETE, (self.evidence,))
        with self.assertRaises(ContractError):
            RetrievalResult("q1", "demo", ResultState.COMPLETE, (self.evidence, self.evidence))

    def test_conflicting_assertions_keep_independent_provenance(self) -> None:
        first = Assertion(
            "demo",
            self.assertion,
            self.entities[0],
            "WORKS_AT",
            self.entities[1],
            (self.ref,),
            Validity(self.now),
            self.now,
            "extract:v1",
        )
        second = replace(
            first, id=stable_id("assertion", "claim:2"), object_id=entity_id("demo", "Org", "crm:2")
        )
        self.assertNotEqual(first.id, second.id)
        self.assertEqual(first.sources, second.sources)

    def test_partial_write_cannot_publish(self) -> None:
        revision = SourceRevision(
            "demo",
            self.ref.source_id,
            self.ref.revision_id,
            "retained/1",
            "git:1",
            self.now,
            "nfc-lf:v1",
        )
        issue = Diagnostic(ErrorCode.PARTIAL_WRITE, "graph")
        receipt = IngestionReceipt(
            revision, frozenset({"graph"}), (StoreWrite("graph", WriteState.UNKNOWN, issue),)
        )
        self.assertFalse(receipt.ready_to_publish)
        complete = replace(receipt, writes=(StoreWrite("graph", WriteState.COMPLETE),))
        self.assertTrue(complete.ready_to_publish)
        with self.assertRaises(ContractError):
            replace(complete, required_stores=frozenset({"graph", "passages"}))

    def test_answers_require_citations_or_abstention_reason(self) -> None:
        with self.assertRaises(ContractError):
            Answer("q1", "Unsupported answer", (), False)
        with self.assertRaises(ContractError):
            Answer("q1", "Insufficient evidence", (), True)

    def test_wire_resource_and_unicode_limits(self) -> None:
        for text in ("x" * 1_048_577, "é" * 524_289, "\ud800"):
            with self.assertRaises(ContractError):
                load_result(text)

    def test_diagnostic_types_are_strict(self) -> None:
        issue = Diagnostic(ErrorCode.TIMEOUT, "graph")
        result = RetrievalResult("q1", "demo", ResultState.PARTIAL, diagnostics=(issue,))
        payload = json.loads(dump_result(result))
        payload["diagnostics"][0]["retryable"] = 1
        with self.assertRaises(ContractError):
            load_result(json.dumps(payload))
