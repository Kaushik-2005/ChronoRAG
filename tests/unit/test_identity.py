import unittest

from chronorag.contracts.identity import (
    entity_id,
    normalized_text,
    revision_id,
    source_id,
    stable_id,
)
from chronorag.errors import ContractError


class IdentityTests(unittest.TestCase):
    def test_version_one_identity_is_frozen(self) -> None:
        self.assertEqual(
            source_id("demo", "notes.md"),
            "source:v1:2b67070224935632e65b06da3c3abc22119cf3e04c599ae0383d5b96c656fc94",
        )

    def test_line_endings_and_unicode_are_canonical(self) -> None:
        self.assertEqual(normalized_text("cafe\u0301\r\n"), "café\n")
        self.assertEqual(source_id("demo", "cafe\u0301"), source_id("demo", "café"))

    def test_collection_and_case_separate_identity(self) -> None:
        self.assertNotEqual(source_id("one", "A.md"), source_id("two", "A.md"))
        self.assertNotEqual(source_id("one", "A.md"), source_id("one", "a.md"))

    def test_component_boundaries_cannot_collide(self) -> None:
        self.assertNotEqual(stable_id("chunk", "a:b", "c"), stable_id("chunk", "a", "b:c"))

    def test_revision_tracks_original_bytes_and_upstream_revision(self) -> None:
        source = source_id("demo", "notes.md")
        first = revision_id(source, "git:1", b"line\n")
        self.assertEqual(first, revision_id(source, "git:1", b"line\n"))
        self.assertNotEqual(first, revision_id(source, "git:1", b"line\r\n"))
        self.assertNotEqual(first, revision_id(source, "git:2", b"line\n"))

    def test_external_entity_keys_do_not_collapse_names(self) -> None:
        self.assertNotEqual(
            entity_id("demo", "Person", "hr:1"), entity_id("demo", "Person", "hr:2")
        )

    def test_invalid_identity_inputs(self) -> None:
        for collection in ("", "Demo", "../demo", "a" * 65):
            with self.subTest(collection=collection), self.assertRaises(ContractError):
                source_id(collection, "notes.md")
        with self.assertRaises(ContractError):
            stable_id("source", "bad\x00text")
        with self.assertRaises(ContractError):
            stable_id("source")
        with self.assertRaises(ContractError):
            source_id("demo", "bad\ud800text")
