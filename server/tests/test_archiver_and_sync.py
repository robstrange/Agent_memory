"""Unit tests for the 90-day cold transcript archiver and periodic git sync."""

from __future__ import annotations

import datetime as dt
import subprocess
import tempfile
import unittest
from pathlib import Path

from agent_memory.archiver import archive_old_transcripts
from agent_memory.config import ALL_CATEGORIES, MemoryConfig, NAMESPACES
from agent_memory.embeddings import NullEmbeddingProvider
from agent_memory.frontmatter import dump_frontmatter, parse_frontmatter
from agent_memory.indexer import HybridIndex
from agent_memory.schema import validate_repo
from agent_memory.service import MemoryService
from agent_memory.sync import sync_repo


def _git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(cwd), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip()


def _init_repo_with_origin(base: Path) -> tuple[Path, Path]:
    origin = base / "origin.git"
    subprocess.run(
        ["git", "init", "--bare", "--initial-branch=main", str(origin)],
        check=True,
        capture_output=True,
        text=True,
    )
    repo = base / "repo"
    subprocess.run(
        ["git", "init", "--initial-branch=main", str(repo)],
        check=True,
        capture_output=True,
        text=True,
    )
    _git(repo, "config", "user.name", "Test Bot")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "remote", "add", "origin", str(origin))

    (repo / "inbox").mkdir(parents=True, exist_ok=True)
    for ns in NAMESPACES:
        for cat in ALL_CATEGORIES:
            d = repo / ns / cat
            d.mkdir(parents=True, exist_ok=True)
            (d / ".gitkeep").write_text("", encoding="utf-8")
    return repo, origin


def _write_transcript(
    repo: Path,
    rel_path: str,
    doc_id: str,
    title: str,
    body: str,
    created_at: str,
) -> Path:
    parts = Path(rel_path).parts
    ns = parts[0]
    content = dump_frontmatter(
        {
            "id": doc_id,
            "title": title,
            "namespace": ns,
            "tier": "cold",
            "category": "transcripts",
            "status": "active",
            "superseded_by": None,
            "tags": ["transcript"],
            "created_at": created_at,
            "updated_at": created_at,
            "sources": ["hermes"],
            "archive_path": None,
            "summary": f"Transcript summary for {title}",
        },
        body,
    )
    target = repo / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return target


class ArchiverAndSyncTests(unittest.TestCase):
    def test_archive_old_transcripts_moves_raw_preserves_search_and_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            repo, origin = _init_repo_with_origin(base)
            state = base / "state"
            archive = base / "archive"
            archive.mkdir(parents=True, exist_ok=True)

            old_rel = "personal/transcripts/2026/old-design-chat.md"
            recent_rel = "work/transcripts/2026/recent-standup.md"
            old_body = "Detailed transcript discussing geothermal heatpump sizing and hydronic loops."
            recent_body = "Yesterday's sprint standup notes on deployment."

            _write_transcript(
                repo,
                old_rel,
                "mem_old_tx",
                "Geothermal Design Chat",
                old_body,
                "2026-08-01T10:00:00Z",
            )
            _write_transcript(
                repo,
                recent_rel,
                "mem_recent_tx",
                "Recent Standup",
                recent_body,
                "2026-12-01T10:00:00Z",
            )
            _git(repo, "add", "-A")
            _git(repo, "commit", "-m", "seed transcripts")
            _git(repo, "push", "-u", "origin", "main")

            config = MemoryConfig(
                repo_dir=repo,
                state_dir=state,
                archive_dir=archive,
                nightly_time="02:00",
                google_account="robstrange@gmail.com",
                mcp_host="127.0.0.1",
                mcp_port=8765,
                transcript_retention_days=90,
            )
            now = dt.datetime(2026, 12, 10, 3, 0, tzinfo=dt.timezone.utc)
            index = HybridIndex(config.index_db_path, embedding_provider=NullEmbeddingProvider())
            try:
                # Dry-run leaves disk untouched
                dry_res = archive_old_transcripts(
                    config,
                    now=now,
                    dry_run=True,
                    git_sync=True,
                    index=index,
                )
                self.assertEqual(dry_res.archived, 1)
                self.assertEqual(dry_res.archived_paths, (old_rel,))
                self.assertFalse((archive / old_rel).exists())

                # Real archive run
                res = archive_old_transcripts(
                    config,
                    now=now,
                    dry_run=False,
                    git_sync=True,
                    index=index,
                )
                self.assertEqual(res.scanned, 2)
                self.assertEqual(res.archived, 1)
                self.assertEqual(res.skipped_recent, 1)
                self.assertEqual(res.skipped_already_archived, 0)
                self.assertIsNotNone(res.commit_sha)

                # Archive file contains original raw transcript body
                archived_file = archive / old_rel
                self.assertTrue(archived_file.is_file())
                self.assertIn(old_body, archived_file.read_text(encoding="utf-8"))

                # Git repo file is now a valid archived stub without raw transcript body
                stub_meta, stub_body = parse_frontmatter((repo / old_rel).read_text(encoding="utf-8"))
                self.assertEqual(stub_meta["status"], "archived")
                self.assertEqual(stub_meta["archive_path"], old_rel)
                self.assertNotIn("hydronic", stub_body.lower())
                self.assertTrue(validate_repo(repo).ok)

                # Recent transcript remains active
                recent_meta, _ = parse_frontmatter((repo / recent_rel).read_text(encoding="utf-8"))
                self.assertEqual(recent_meta["status"], "active")

                # Archived transcript remains searchable & readable via MemoryService
                svc = MemoryService(config=config, index=index, git_sync=False)
                hits = svc.search_memory("personal", "hydronic")
                self.assertEqual(hits["count"], 1)
                self.assertEqual(hits["hits"][0]["doc_id"], "mem_old_tx")
                full_doc = svc.read_memory("personal", "mem_old_tx")
                self.assertIn(old_body, full_doc["content"])

                # Second run is idempotent
                res2 = archive_old_transcripts(
                    config,
                    now=now,
                    dry_run=False,
                    git_sync=True,
                    index=index,
                )
                self.assertEqual(res2.archived, 0)
                self.assertEqual(res2.skipped_already_archived, 1)
                self.assertEqual(res2.skipped_recent, 1)
                # Confirm commit reached bare origin
                self.assertEqual(_git(repo, "rev-parse", "HEAD"), _git(origin, "rev-parse", "main"))
            finally:
                index.close()

    def test_sync_repo_pulls_merged_pr_and_skips_when_dirty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            repo, origin = _init_repo_with_origin(base)
            state = base / "state"
            archive = base / "archive"
            archive.mkdir(parents=True, exist_ok=True)

            _git(repo, "add", "-A")
            _git(repo, "commit", "-m", "initial")
            _git(repo, "push", "-u", "origin", "main")

            # Simulate a merged Lane B PR pushed to origin from another clone
            other_clone = base / "other"
            subprocess.run(
                ["git", "clone", str(origin), str(other_clone)],
                check=True,
                capture_output=True,
                text=True,
            )
            _git(other_clone, "config", "user.name", "Reviewer")
            _git(other_clone, "config", "user.email", "rev@example.com")
            merged_doc = other_clone / "shared/guidance/merged-rule.md"
            merged_doc.write_text(
                dump_frontmatter(
                    {
                        "id": "mem_merged_pr",
                        "title": "Merged Rule",
                        "namespace": "shared",
                        "tier": "hot",
                        "category": "guidance",
                        "status": "active",
                        "superseded_by": None,
                        "tags": ["pr"],
                        "created_at": "2026-12-10T02:00:00Z",
                        "updated_at": "2026-12-10T02:00:00Z",
                        "sources": ["pr:42"],
                        "archive_path": None,
                        "summary": "Rule merged via Lane B PR.",
                    },
                    "Always verify SyncPullToken works after PR merge.",
                ),
                encoding="utf-8",
            )
            _git(other_clone, "add", "-A")
            _git(other_clone, "commit", "-m", "merge lane B PR")
            _git(other_clone, "push", "origin", "main")

            config = MemoryConfig(
                repo_dir=repo,
                state_dir=state,
                archive_dir=archive,
                nightly_time="02:00",
                google_account="robstrange@gmail.com",
                mcp_host="127.0.0.1",
                mcp_port=8765,
            )
            index = HybridIndex(config.index_db_path, embedding_provider=NullEmbeddingProvider())
            try:
                sync_res = sync_repo(config, index=index)
                self.assertTrue(sync_res.pulled)
                self.assertEqual(sync_res.indexed, 1)
                self.assertIsNone(sync_res.warning)
                self.assertEqual(len(index.search("SyncPullToken", namespaces=("shared",))), 1)

                # Dirty working tree safely skips git pull without clobbering
                (repo / "inbox/untracked.tmp").write_text("dirty", encoding="utf-8")
                dirty_res = sync_repo(config, index=index)
                self.assertFalse(dirty_res.pulled)
                self.assertIn("uncommitted changes", dirty_res.warning or "")
            finally:
                index.close()


if __name__ == "__main__":
    unittest.main()
