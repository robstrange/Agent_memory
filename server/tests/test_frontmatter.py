"""Unit tests for frontmatter parsing and serialization."""

from __future__ import annotations

import unittest

from agent_memory.frontmatter import FrontmatterError, dump_frontmatter, parse_frontmatter


class FrontmatterTests(unittest.TestCase):
    def test_parse_canonical_frontmatter_and_block_list(self) -> None:
        raw = (
            "---\n"
            'id: "mem_001"\n'
            'title: "API: Standards & Notes"\n'
            "namespace: work\n"
            "tier: hot\n"
            "superseded_by: null\n"
            'tags: ["python", "api, v2"]\n'
            "sources:\n"
            '  - "inbox/2026-12-09/note.md"\n'
            '  - "seed:phase1"\n'
            "is_transcript: false\n"
            "---\n\n"
            "# Body\n\nHello world.\n"
        )
        meta, body = parse_frontmatter(raw)
        self.assertEqual(meta["id"], "mem_001")
        self.assertEqual(meta["title"], "API: Standards & Notes")
        self.assertEqual(meta["namespace"], "work")
        self.assertIsNone(meta["superseded_by"])
        self.assertEqual(meta["tags"], ["python", "api, v2"])
        self.assertEqual(meta["sources"], ["inbox/2026-12-09/note.md", "seed:phase1"])
        self.assertIs(meta["is_transcript"], False)
        self.assertEqual(body, "# Body\n\nHello world.\n")

    def test_dump_and_reparse_roundtrip(self) -> None:
        meta = {
            "id": "inb_1",
            "namespace": "shared",
            "tags": ["a", "b"],
            "is_transcript": True,
            "archive_path": None,
        }
        rendered = dump_frontmatter(meta, "## Heading\n\nContent here.")
        parsed, body = parse_frontmatter(rendered)
        self.assertEqual(parsed, meta)
        self.assertEqual(body, "## Heading\n\nContent here.\n")

    def test_missing_delimiters_raise(self) -> None:
        with self.assertRaises(FrontmatterError):
            parse_frontmatter("# No frontmatter\n")
        with self.assertRaises(FrontmatterError):
            parse_frontmatter("---\nid: 1\n# unclosed\n")


if __name__ == "__main__":
    unittest.main()
