"""Unit tests for repository schema and frontmatter validation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from agent_memory.cli import main as cli_main
from agent_memory.config import ALL_CATEGORIES, NAMESPACES
from agent_memory.frontmatter import dump_frontmatter
from agent_memory.schema import validate_repo


def _make_empty_repo(root: Path) -> None:
    (root / "inbox").mkdir(parents=True, exist_ok=True)
    for ns in NAMESPACES:
        for cat in ALL_CATEGORIES:
            (root / ns / cat).mkdir(parents=True, exist_ok=True)


class SchemaTests(unittest.TestCase):
    def test_actual_repository_passes_validation(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        result = validate_repo(repo_root)
        self.assertTrue(result.ok, msg=f"Unexpected issues: {result.issues}")
        self.assertGreaterEqual(result.files_checked, 5)

    def test_mismatched_namespace_and_tier_are_flagged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_empty_repo(root)
            bad_doc = dump_frontmatter(
                {
                    "id": "mem_bad_1",
                    "title": "Bad Doc",
                    "namespace": "personal",  # lives in work/
                    "tier": "cold",           # guidance must be hot
                    "category": "guidance",
                    "status": "active",
                    "tags": [],
                    "created_at": "2026-12-09T02:00:00Z",
                    "updated_at": "2026-12-09T02:00:00Z",
                    "sources": ["seed"],
                    "summary": "Mismatch test.",
                },
                "Body text.",
            )
            (root / "work" / "guidance" / "bad.md").write_text(bad_doc, encoding="utf-8")

            result = validate_repo(root)
            self.assertFalse(result.ok)
            messages = [issue.message for issue in result.issues]
            self.assertTrue(any("does not match folder" in m for m in messages))
            self.assertTrue(any("'tier' must be 'hot'" in m for m in messages))

    def test_superseded_requires_superseded_by(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_empty_repo(root)
            doc = dump_frontmatter(
                {
                    "id": "mem_old",
                    "title": "Old Decision",
                    "namespace": "shared",
                    "tier": "hot",
                    "category": "decisions",
                    "status": "superseded",
                    "superseded_by": None,
                    "tags": ["arch"],
                    "created_at": "2026-12-09T02:00:00Z",
                    "updated_at": "2026-12-09T02:00:00Z",
                    "sources": ["seed"],
                    "summary": "Old choice.",
                },
                "Replaced later.",
            )
            (root / "shared" / "decisions" / "old.md").write_text(doc, encoding="utf-8")

            result = validate_repo(root)
            self.assertFalse(result.ok)
            self.assertTrue(any("superseded_by" in i.message for i in result.issues))

    def test_duplicate_ids_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_empty_repo(root)
            for idx, ns in enumerate(("personal", "work")):
                doc = dump_frontmatter(
                    {
                        "id": "mem_dup",
                        "title": f"Doc {idx}",
                        "namespace": ns,
                        "tier": "hot",
                        "category": "projects",
                        "status": "active",
                        "tags": [],
                        "created_at": "2026-12-09T02:00:00Z",
                        "updated_at": "2026-12-09T02:00:00Z",
                        "sources": ["seed"],
                        "summary": "Dup test.",
                    },
                    "Content.",
                )
                (root / ns / "projects" / "proj.md").write_text(doc, encoding="utf-8")

            result = validate_repo(root)
            self.assertFalse(result.ok)
            self.assertTrue(any("Duplicate id" in i.message for i in result.issues))

    def test_cli_new_inbox_note_creates_valid_entry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_empty_repo(root)
            rc = cli_main(
                [
                    "new-inbox-note",
                    "--repo",
                    str(root),
                    "--namespace",
                    "work",
                    "--category",
                    "decisions",
                    "--client",
                    "hermes-iphone",
                    "--title",
                    "Adopt SQLite WAL",
                    "--body",
                    "Use WAL mode for concurrent reads on Mac Mini.",
                    "--tag",
                    "sqlite",
                ]
            )
            self.assertEqual(rc, 0)
            result = validate_repo(root)
            self.assertTrue(result.ok, msg=f"Issues: {result.issues}")
            self.assertEqual(result.files_checked, 1)


if __name__ == "__main__":
    unittest.main()
