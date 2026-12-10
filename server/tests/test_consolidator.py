"""Unit tests for the nightly consolidator, Lane A/B routing, and Git/PR handling."""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from agent_memory.config import ALL_CATEGORIES, MemoryConfig, NAMESPACES
from agent_memory.consolidator import (
    ConsolidationError,
    ExistingDocSummary,
    InboxEntry,
    PlannedAction,
    classify_lane,
    parse_plan_json,
    run_consolidation,
    validate_planned_action,
)
from agent_memory.embeddings import NullEmbeddingProvider
from agent_memory.frontmatter import dump_frontmatter, parse_frontmatter
from agent_memory.indexer import HybridIndex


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
    (repo / "meta").mkdir(parents=True, exist_ok=True)
    (repo / "meta" / "consolidation-runs.jsonl").write_text("", encoding="utf-8")
    return repo, origin


def _write_canonical(
    repo: Path,
    rel_path: str,
    doc_id: str,
    title: str,
    body: str,
) -> Path:
    parts = Path(rel_path).parts
    ns, cat = parts[0], parts[1]
    tier = "hot" if cat in ("guidance", "people", "projects", "decisions") else "cold"
    content = dump_frontmatter(
        {
            "id": doc_id,
            "title": title,
            "namespace": ns,
            "tier": tier,
            "category": cat,
            "status": "active",
            "superseded_by": None,
            "tags": ["seed"],
            "created_at": "2026-12-01T00:00:00Z",
            "updated_at": "2026-12-01T00:00:00Z",
            "sources": ["seed"],
            "archive_path": None,
            "summary": f"Summary of {title}",
        },
        body,
    )
    target = repo / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return target


def _write_inbox(
    repo: Path,
    rel_path: str,
    entry_id: str,
    *,
    namespace: str,
    suggested_category: str,
    title: str,
    body: str,
    confidence: str = "high",
) -> Path:
    content = dump_frontmatter(
        {
            "id": entry_id,
            "title": title,
            "namespace": namespace,
            "suggested_category": suggested_category,
            "source_client": "hermes-iphone",
            "captured_at": "2026-12-10T01:00:00Z",
            "confidence": confidence,
            "is_transcript": False,
            "tags": ["capture"],
        },
        body,
    )
    target = repo / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return target


class _FakePlanner:
    model_name = "fake-gemini-2.5-flash"

    def __init__(self, actions: list[PlannedAction]) -> None:
        self._actions = actions
        self.calls: list[tuple[list[str], list[str]]] = []

    def plan(
        self,
        inbox_entries: list[InboxEntry],
        existing_docs: list[ExistingDocSummary],
    ) -> list[PlannedAction]:
        self.calls.append(
            ([e.entry_id for e in inbox_entries], [d.rel_path for d in existing_docs])
        )
        return self._actions


class ConsolidatorTests(unittest.TestCase):
    def test_classify_lane_deterministic_rules(self) -> None:
        inbox_by_id = {
            "inb_journal": InboxEntry(
                entry_id="inb_journal",
                rel_path="inbox/2026-12-10/a.md",
                namespace="work",
                suggested_category="journal",
                title="Daily",
                source_client="mcp",
                captured_at="2026-12-10T01:00:00Z",
                confidence="high",
                is_transcript=False,
                tags=(),
                body="Shipped feature.",
            ),
            "inb_low": InboxEntry(
                entry_id="inb_low",
                rel_path="inbox/2026-12-10/b.md",
                namespace="personal",
                suggested_category="projects",
                title="Uncertain",
                source_client="mcp",
                captured_at="2026-12-10T01:00:00Z",
                confidence="low",
                is_transcript=False,
                tags=(),
                body="Maybe start a garden.",
            ),
            "inb_guid": InboxEntry(
                entry_id="inb_guid",
                rel_path="inbox/2026-12-10/c.md",
                namespace="shared",
                suggested_category="guidance",
                title="Rule",
                source_client="mcp",
                captured_at="2026-12-10T01:00:00Z",
                confidence="high",
                is_transcript=False,
                tags=(),
                body="Update protocol.",
            ),
        }

        # Episodic journal -> Lane A
        lane, reasons = classify_lane(
            PlannedAction(
                source_inbox_ids=("inb_journal",),
                action="create",
                target_path="work/journal/2026/2026-12-10.md",
                namespace="work",
                category="journal",
                title="Work Log",
                summary="Shipped feature.",
                tags=("work",),
                body="Shipped feature.",
            ),
            inbox_by_id,
        )
        self.assertEqual((lane, reasons), ("A", []))

        # New decision creation -> Lane A; decision update -> Lane B
        lane_dec_new, _ = classify_lane(
            PlannedAction(
                source_inbox_ids=("inb_journal",),
                action="create",
                target_path="work/decisions/use-wal.md",
                namespace="work",
                category="decisions",
                title="Use WAL",
                summary="Use WAL.",
                tags=(),
                body="Use SQLite WAL mode.",
            ),
            inbox_by_id,
        )
        self.assertEqual(lane_dec_new, "A")

        lane_dec_upd, reasons_dec_upd = classify_lane(
            PlannedAction(
                source_inbox_ids=("inb_journal",),
                action="update",
                target_path="work/decisions/use-wal.md",
                namespace="work",
                category="decisions",
                title="Use WAL",
                summary="Updated WAL settings.",
                tags=(),
                body="Updated.",
            ),
            inbox_by_id,
        )
        self.assertEqual(lane_dec_upd, "B")
        self.assertIn("decision_modification", reasons_dec_upd)

        # Guidance edit -> Lane B
        lane_g, reasons_g = classify_lane(
            PlannedAction(
                source_inbox_ids=("inb_journal",),
                action="update",
                target_path="shared/guidance/agent-protocol.md",
                namespace="shared",
                category="guidance",
                title="Protocol",
                summary="Updated protocol.",
                tags=(),
                body="Updated protocol.",
            ),
            inbox_by_id,
        )
        self.assertEqual(lane_g, "B")
        self.assertIn("guidance_edit", reasons_g)
        self.assertIn("cross_namespace_move", reasons_g)

        # Inbox suggested_category=guidance forces Lane B even if target is journal
        lane_gs, reasons_gs = classify_lane(
            PlannedAction(
                source_inbox_ids=("inb_guid",),
                action="create",
                target_path="shared/journal/2026/2026-12-10.md",
                namespace="shared",
                category="journal",
                title="Rule",
                summary="Rule.",
                tags=(),
                body="Rule.",
            ),
            inbox_by_id,
        )
        self.assertEqual(lane_gs, "B")
        self.assertIn("guidance_source", reasons_gs)

        # Supersede -> Lane B
        lane_s, reasons_s = classify_lane(
            PlannedAction(
                source_inbox_ids=("inb_journal",),
                action="supersede",
                target_path="work/decisions/new-db.md",
                namespace="work",
                category="decisions",
                title="New DB",
                summary="Switch DB.",
                tags=(),
                body="Switch DB.",
                supersedes_path="work/decisions/old-db.md",
            ),
            inbox_by_id,
        )
        self.assertEqual(lane_s, "B")
        self.assertIn("contradiction_supersede", reasons_s)

        # Low-confidence inbox entry -> Lane B
        lane_l, reasons_l = classify_lane(
            PlannedAction(
                source_inbox_ids=("inb_low",),
                action="create",
                target_path="personal/projects/garden.md",
                namespace="personal",
                category="projects",
                title="Garden",
                summary="Garden.",
                tags=(),
                body="Maybe start a garden.",
                confidence="high",
            ),
            inbox_by_id,
        )
        self.assertEqual(lane_l, "B")
        self.assertIn("low_confidence", reasons_l)

    def test_parse_plan_json_and_path_validation(self) -> None:
        raw = """```json
        {
          "actions": [
            {
              "source_inbox_ids": ["inb_1"],
              "action": "create",
              "target_path": "/work/journal/2026/2026-12-10.md",
              "namespace": "work",
              "category": "journal",
              "title": "Test",
              "summary": "Summary",
              "tags": ["t1"],
              "body": "Body text",
              "supersedes_path": null,
              "reason": "Daily log",
              "confidence": "high",
              "is_cross_namespace_move": false
            }
          ]
        }
        ```"""
        parsed = parse_plan_json(raw)
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0].target_path, "work/journal/2026/2026-12-10.md")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inbox_by_id = {
                "inb_1": InboxEntry(
                    entry_id="inb_1",
                    rel_path="inbox/2026-12-10/note.md",
                    namespace="work",
                    suggested_category="journal",
                    title="Test",
                    source_client="mcp",
                    captured_at="2026-12-10T01:00:00Z",
                    confidence="high",
                    is_transcript=False,
                    tags=(),
                    body="Body",
                )
            }
            bad_traversal = PlannedAction(
                source_inbox_ids=("inb_1",),
                action="create",
                target_path="work/journal/../../etc/passwd.md",
                namespace="work",
                category="journal",
                title="Bad",
                summary="Bad",
                tags=(),
                body="Bad",
            )
            with self.assertRaises(ConsolidationError):
                validate_planned_action(bad_traversal, root, inbox_by_id)

    def test_end_to_end_lane_a_and_lane_b_with_pr_dedup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            repo, origin = _init_repo_with_origin(base)
            state = base / "state"
            archive = base / "archive"
            archive.mkdir(parents=True, exist_ok=True)

            _write_canonical(
                repo,
                "shared/guidance/agent-protocol.md",
                "mem_proto",
                "Protocol",
                "Rule 1: Always search before asking.",
            )
            _write_canonical(
                repo,
                "work/decisions/old-queue.md",
                "mem_old_queue",
                "Queue Decision",
                "Use RabbitMQ for async jobs.",
            )

            _write_inbox(
                repo,
                "inbox/2026-12-10/010000-hermes-a1.md",
                "inb_work_log",
                namespace="work",
                suggested_category="journal",
                title="Deployed Indexer",
                body="Rolled out sqlite-vec index with ghp_Z9y8X7w6V5u4T3s2R1q0P9o8N7m6L5k4.",
            )
            _write_inbox(
                repo,
                "inbox/2026-12-10/010500-hermes-b2.md",
                "inb_guid_chg",
                namespace="shared",
                suggested_category="guidance",
                title="Protocol Rule",
                body="Also call list_recent when catching up.",
            )
            _write_inbox(
                repo,
                "inbox/2026-12-10/011000-hermes-c3.md",
                "inb_sup_dec",
                namespace="work",
                suggested_category="decisions",
                title="Queue Switch",
                body="Switch from RabbitMQ to SQLite queue.",
            )
            _write_inbox(
                repo,
                "inbox/2026-12-10/011500-hermes-d4.md",
                "inb_already_pr",
                namespace="shared",
                suggested_category="guidance",
                title="Pending In PR",
                body="Already waiting in an open PR.",
            )

            _git(repo, "add", "-A")
            _git(repo, "commit", "-m", "initial seed")
            _git(repo, "push", "-u", "origin", "main")

            config = MemoryConfig(
                repo_dir=repo,
                state_dir=state,
                archive_dir=archive,
                nightly_time="02:00",
                google_account="robstrange@gmail.com",
                mcp_host="127.0.0.1",
                mcp_port=8765,
            )

            planner = _FakePlanner(
                [
                    PlannedAction(
                        source_inbox_ids=("inb_work_log",),
                        action="create",
                        target_path="work/journal/2026/2026-12-10-indexer.md",
                        namespace="work",
                        category="journal",
                        title="Deployed Indexer",
                        summary="Rolled out sqlite-vec hybrid index.",
                        tags=("indexer",),
                        body="Rolled out sqlite-vec index with ghp_Z9y8X7w6V5u4T3s2R1q0P9o8N7m6L5k4.",
                        reason="Episodic journal entry",
                    ),
                    PlannedAction(
                        source_inbox_ids=("inb_guid_chg",),
                        action="update",
                        target_path="shared/guidance/agent-protocol.md",
                        namespace="shared",
                        category="guidance",
                        title="Protocol",
                        summary="Search before asking and check list_recent.",
                        tags=("protocol",),
                        body="Rule 1: Always search before asking.\nRule 2: Call list_recent when catching up.",
                        reason="Guidance update",
                    ),
                    PlannedAction(
                        source_inbox_ids=("inb_sup_dec",),
                        action="supersede",
                        target_path="work/decisions/sqlite-queue.md",
                        namespace="work",
                        category="decisions",
                        title="Use SQLite Queue",
                        summary="Replaced RabbitMQ with SQLite queue.",
                        tags=("queue",),
                        body="Use SQLite queue instead of RabbitMQ.",
                        supersedes_path="work/decisions/old-queue.md",
                        reason="Supersedes old queue decision",
                    ),
                ]
            )

            pr_calls: list[tuple[str, str, str]] = []

            def fake_pr_creator(_repo_dir: Path, branch: str, title: str, body: str) -> str:
                pr_calls.append((branch, title, body))
                return "https://github.com/robstrange/Agent_memory/pull/42"

            index = HybridIndex(config.index_db_path, embedding_provider=NullEmbeddingProvider())
            try:
                res = run_consolidation(
                    config,
                    planner=planner,
                    git_sync=True,
                    pending_pr_inbox_ids={"inb_already_pr"},
                    pr_creator=fake_pr_creator,
                    index=index,
                )

                self.assertEqual(res.status, "ok", res.error)
                self.assertEqual(res.inbox_found, 4)
                self.assertEqual(res.inbox_processed, 3)
                self.assertEqual(res.skipped_pending_pr, 1)
                self.assertEqual(res.lane_a_actions, 1)
                self.assertEqual(res.lane_b_actions, 2)
                self.assertIsNotNone(res.lane_a_commit)
                self.assertTrue((res.lane_b_branch or "").startswith("consolidate/lane-b-"))
                self.assertEqual(res.lane_b_pr_url, "https://github.com/robstrange/Agent_memory/pull/42")

                # Verify main branch state:
                self.assertEqual(_git(repo, "rev-parse", "--abbrev-ref", "HEAD"), "main")
                # Lane A file exists on main with secret redacted
                lane_a_file = repo / "work/journal/2026/2026-12-10-indexer.md"
                self.assertTrue(lane_a_file.is_file())
                lane_a_text = lane_a_file.read_text(encoding="utf-8")
                self.assertIn("[REDACTED:GITHUB_TOKEN]", lane_a_text)
                self.assertNotIn("ghp_Z9y8X7w6V5u4T3s2R1q0P9o8N7m6L5k4", lane_a_text)
                # Lane A inbox deleted, Lane B + pending inbox preserved on main
                self.assertFalse((repo / "inbox/2026-12-10/010000-hermes-a1.md").exists())
                self.assertTrue((repo / "inbox/2026-12-10/010500-hermes-b2.md").exists())
                self.assertTrue((repo / "inbox/2026-12-10/011000-hermes-c3.md").exists())
                self.assertTrue((repo / "inbox/2026-12-10/011500-hermes-d4.md").exists())

                # Audit log appended on main
                audit_lines = (repo / "meta/consolidation-runs.jsonl").read_text(encoding="utf-8").splitlines()
                self.assertEqual(len(audit_lines), 1)
                audit_entry = json.loads(audit_lines[0])
                self.assertEqual(audit_entry["lane_a_actions"], 1)
                self.assertEqual(audit_entry["lane_b_actions"], 2)

                # HybridIndex sees Lane A document immediately
                work_hits = index.search("sqlite-vec", namespaces=("work",))
                self.assertGreaterEqual(len(work_hits), 1)
                self.assertEqual(work_hits[0].path, "work/journal/2026/2026-12-10-indexer.md")

                # Verify Lane B PR payload & branch contents in bare origin
                self.assertEqual(len(pr_calls), 1)
                branch, _, pr_body = pr_calls[0]
                self.assertIn("inb_guid_chg", pr_body)
                self.assertIn("inb_sup_dec", pr_body)

                sup_file_on_branch = _git(repo, "show", f"{branch}:work/decisions/old-queue.md")
                sup_meta, _ = parse_frontmatter(sup_file_on_branch)
                self.assertEqual(sup_meta["status"], "superseded")
                self.assertTrue(str(sup_meta["superseded_by"]).startswith("mem_work_"))

                guid_on_branch = _git(repo, "show", f"{branch}:shared/guidance/agent-protocol.md")
                self.assertIn("list_recent", guid_on_branch)
                # Verify origin has both main and Lane B branch pushed
                remote_branches = _git(origin, "branch", "--list")
                self.assertIn("main", remote_branches)
                self.assertIn(branch, remote_branches)
            finally:
                index.close()

    def test_validation_failure_rolls_back_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            repo, _ = _init_repo_with_origin(base)
            state = base / "state"
            archive = base / "archive"
            archive.mkdir(parents=True, exist_ok=True)

            _write_inbox(
                repo,
                "inbox/2026-12-10/020000-hermes-e5.md",
                "inb_bad_plan",
                namespace="work",
                suggested_category="journal",
                title="Bad Plan",
                body="Some note.",
            )
            _git(repo, "add", "-A")
            _git(repo, "commit", "-m", "seed")
            _git(repo, "push", "-u", "origin", "main")

            config = MemoryConfig(
                repo_dir=repo,
                state_dir=state,
                archive_dir=archive,
                nightly_time="02:00",
                google_account="robstrange@gmail.com",
                mcp_host="127.0.0.1",
                mcp_port=8765,
            )
            bad_planner = _FakePlanner(
                [
                    PlannedAction(
                        source_inbox_ids=("inb_bad_plan",),
                        action="create",
                        target_path="work/journal/../escape.md",
                        namespace="work",
                        category="journal",
                        title="Escape",
                        summary="Invalid path.",
                        tags=(),
                        body="Should not be written.",
                    )
                ]
            )
            res = run_consolidation(config, planner=bad_planner, git_sync=True)
            self.assertEqual(res.status, "error")
            self.assertIn("target_path", res.error or "")
            self.assertTrue((repo / "inbox/2026-12-10/020000-hermes-e5.md").is_file())
            self.assertEqual(_git(repo, "status", "--porcelain"), "")


if __name__ == "__main__":
    unittest.main()
