"""Unit tests for ScopeAuth and MemoryService tools."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from agent_memory.auth import ScopeAuth, generate_tokens
from agent_memory.config import ALL_CATEGORIES, MemoryConfig, NAMESPACES
from agent_memory.embeddings import NullEmbeddingProvider
from agent_memory.frontmatter import dump_frontmatter
from agent_memory.indexer import HybridIndex
from agent_memory.schema import validate_repo
from agent_memory.service import MemoryService, ScopeViolationError


def _setup_repo(root: Path) -> None:
    (root / "inbox").mkdir(parents=True, exist_ok=True)
    for ns in NAMESPACES:
        for cat in ALL_CATEGORIES:
            (root / ns / cat).mkdir(parents=True, exist_ok=True)


def _write_canonical(
    root: Path,
    rel_path: str,
    doc_id: str,
    title: str,
    body: str,
    *,
    status: str = "active",
    archive_path: str | None = None,
) -> None:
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
            "status": status,
            "superseded_by": None,
            "tags": ["unit"],
            "created_at": "2026-12-09T01:00:00Z",
            "updated_at": "2026-12-09T02:00:00Z",
            "sources": ["seed"],
            "archive_path": archive_path,
            "summary": f"Summary of {title}",
        },
        body,
    )
    target = root / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")


class AuthAndServiceTests(unittest.TestCase):
    def test_scope_auth_is_strictly_one_to_one_and_fail_closed(self) -> None:
        tokens = generate_tokens()
        self.assertEqual(len(set(tokens.values())), 3)

        auth = ScopeAuth(
            {
                "work": tokens["MCP_TOKEN_WORK"],
                "personal": tokens["MCP_TOKEN_PERSONAL"],
                "all": "",  # Unconfigured must fail closed
            }
        )
        self.assertTrue(auth.verify("work", f"Bearer {tokens['MCP_TOKEN_WORK']}"))
        self.assertFalse(auth.verify("personal", f"Bearer {tokens['MCP_TOKEN_WORK']}"))
        self.assertFalse(auth.verify("all", f"Bearer {tokens['MCP_TOKEN_WORK']}"))
        self.assertFalse(auth.verify("all", f"Bearer {tokens['MCP_TOKEN_ALL']}"))
        self.assertFalse(auth.verify("work", None))
        self.assertFalse(auth.verify("work", "Basic abc"))

    def test_service_namespace_isolation_guidance_archive_and_live_log(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            repo = base / "repo"
            state = base / "state"
            archive = base / "archive"
            _setup_repo(repo)
            archive.mkdir(parents=True, exist_ok=True)

            _write_canonical(
                repo,
                "shared/guidance/agent-protocol.md",
                "mem_proto",
                "Protocol",
                "Shared rule: always bootstrap.",
            )
            _write_canonical(
                repo,
                "work/guidance/standards.md",
                "mem_work_std",
                "Work Standards",
                "Work rule: use ProblemDetails.",
            )
            _write_canonical(
                repo,
                "personal/guidance/home.md",
                "mem_home",
                "Home Preferences",
                "Personal secret hobby: woodworking.",
            )
            _write_canonical(
                repo,
                "work/projects/alpha.md",
                "mem_alpha",
                "Project Alpha",
                "Alpha project details.",
            )

            # Archived transcript in personal/transcripts/
            rel_archive = "personal/transcripts/2026/old-chat.md"
            (archive / rel_archive).parent.mkdir(parents=True, exist_ok=True)
            (archive / rel_archive).write_text(
                "Full raw archived transcript text from 120 days ago.",
                encoding="utf-8",
            )
            _write_canonical(
                repo,
                "personal/transcripts/2026/old-chat.md",
                "mem_arch",
                "Old Chat",
                "Stub only; body moved to archive.",
                status="archived",
                archive_path=rel_archive,
            )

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
                index.index_repo(repo, archive_dir=archive)
                svc = MemoryService(config=config, index=index, git_sync=False)

                # 1. get_guidance on work scope includes shared+work, never personal.
                work_g = svc.get_guidance("work")
                self.assertEqual(work_g["active_scope"], "work+shared")
                paths = [g["path"] for g in work_g["core_guidance"]]
                self.assertIn("shared/guidance/agent-protocol.md", paths)
                self.assertIn("work/guidance/standards.md", paths)
                self.assertNotIn("personal/guidance/home.md", paths)
                self.assertEqual([p["doc_id"] for p in work_g["active_projects_summary"]], ["mem_alpha"])

                # 2. Cross-scope search & read raise ScopeViolationError.
                with self.assertRaises(ScopeViolationError):
                    svc.search_memory("work", "woodworking", namespaces=["personal"])
                with self.assertRaises(ScopeViolationError):
                    svc.read_memory("work", "mem_home")

                # 3. Archived transcript reads full text transparently from archive_dir on personal scope.
                arch_doc = svc.read_memory("personal", "mem_arch", max_chars=25, offset=0)
                self.assertEqual(arch_doc["content"], "Full raw archived transcr")
                self.assertTrue(arch_doc["has_more"])
                arch_doc2 = svc.read_memory("personal", "mem_arch", max_chars=100, offset=25)
                self.assertEqual(arch_doc2["content"], "ipt text from 120 days ago.")
                self.assertFalse(arch_doc2["has_more"])

                # 4. log_memory on 'all' requires explicit namespace.
                with self.assertRaises(ValueError):
                    svc.log_memory("all", content="Some note", title="Missing NS")

                # 5. log_memory redacts secrets, passes repo validation, and is immediately searchable.
                fake_gh = "ghp_" + "Z9y8X7w6V5u4T3s2R1q0P9o8N7m6L5k4"
                logged = svc.log_memory(
                    scope="work",
                    title="Hermes Capture",
                    content=f"Captured decision about TailscaleServeToken with {fake_gh}",
                    suggested_category="decisions",
                    source_client="hermes-iphone",
                )
                self.assertEqual(logged["namespace"], "work")
                self.assertEqual(logged["redactions_applied"], ["GITHUB_TOKEN"])
                self.assertTrue(validate_repo(repo).ok)

                live_hits = svc.search_memory("work", "TailscaleServeToken")
                self.assertEqual(live_hits["count"], 1)
                self.assertTrue(live_hits["hits"][0]["is_inbox"])
                self.assertNotIn(fake_gh, live_hits["hits"][0]["snippet"])

                recent = svc.list_recent("work", days=1)
                self.assertGreaterEqual(recent["count"], 1)
            finally:
                index.close()


if __name__ == "__main__":
    unittest.main()
