"""Unit tests for Google Drive Hot-layer mirror and Inbox sweep."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path

from agent_memory.config import ALL_CATEGORIES, MemoryConfig, NAMESPACES
from agent_memory.embeddings import NullEmbeddingProvider
from agent_memory.frontmatter import dump_frontmatter
from agent_memory.gdrive_sync import (
    DriveItem,
    DriveSyncError,
    FOLDER_MIME,
    GDOC_MIME,
    INBOX_FOLDER,
    PERSONAL_SHARED_MIRROR_FOLDER,
    PROCESSED_FOLDER,
    WORK_MIRROR_FOLDER,
    collect_hot_layer_files,
    sync_gdrive,
)
from agent_memory.indexer import HybridIndex
from agent_memory.redact import scan_repo
from agent_memory.schema import validate_repo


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


def _write_doc(
    repo: Path,
    rel_path: str,
    doc_id: str,
    title: str,
    body: str,
    *,
    status: str = "active",
    superseded_by: str | None = None,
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
            "status": status,
            "superseded_by": superseded_by,
            "tags": ["unit"],
            "created_at": "2026-12-09T00:00:00Z",
            "updated_at": "2026-12-09T00:00:00Z",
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


@dataclass
class _FakeNode:
    file_id: str
    parent_id: str
    name: str
    mime_type: str
    content: str = ""
    app_properties: dict[str, str] | None = None
    trashed: bool = False


class FakeDriveBackend:
    """In-memory Google Drive backend implementing DriveBackend."""

    def __init__(self, email: str = "robstrange@gmail.com") -> None:
        self.email = email
        self._seq = 1
        self.nodes: dict[str, _FakeNode] = {
            "root": _FakeNode("root", "", "My Drive", FOLDER_MIME),
        }
        self.upsert_calls = 0

    def _next_id(self) -> str:
        val = f"f_{self._seq}"
        self._seq += 1
        return val

    def get_authenticated_email(self) -> str | None:
        return self.email

    def ensure_folder(self, parent_id: str | None, name: str) -> str:
        pid = parent_id or "root"
        for node in self.nodes.values():
            if not node.trashed and node.parent_id == pid and node.mime_type == FOLDER_MIME and node.name == name:
                return node.file_id
        fid = self._next_id()
        self.nodes[fid] = _FakeNode(fid, pid, name, FOLDER_MIME)
        return fid

    def list_children(self, folder_id: str) -> list[DriveItem]:
        return [
            DriveItem(
                file_id=n.file_id,
                name=n.name,
                mime_type=n.mime_type,
                modified_time="2026-12-10T00:00:00Z",
                app_properties=dict(n.app_properties or {}),
            )
            for n in self.nodes.values()
            if not n.trashed and n.parent_id == folder_id
        ]

    def upsert_markdown(
        self,
        parent_id: str,
        name: str,
        content: str,
        content_sha256: str,
        rel_path: str,
        existing_file_id: str | None = None,
    ) -> str:
        self.upsert_calls += 1
        props = {
            "agent_memory_sha256": content_sha256,
            "agent_memory_rel_path": rel_path,
        }
        if existing_file_id and existing_file_id in self.nodes:
            node = self.nodes[existing_file_id]
            node.name = name
            node.content = content
            node.app_properties = props
            return existing_file_id
        fid = self._next_id()
        self.nodes[fid] = _FakeNode(
            fid,
            parent_id,
            name,
            "text/markdown",
            content=content,
            app_properties=props,
        )
        return fid

    def trash_file(self, file_id: str) -> None:
        if file_id in self.nodes:
            self.nodes[file_id].trashed = True

    def download_text(self, item: DriveItem) -> str:
        return self.nodes[item.file_id].content

    def move_file(self, file_id: str, old_parent_id: str, new_parent_id: str) -> None:
        node = self.nodes[file_id]
        if node.parent_id == old_parent_id:
            node.parent_id = new_parent_id

    def add_inbox_file(
        self,
        root_folder: str,
        name: str,
        content: str,
        *,
        mime_type: str = "text/markdown",
        subfolder: str | None = None,
    ) -> str:
        root_id = self.ensure_folder(None, root_folder)
        inbox_id = self.ensure_folder(root_id, INBOX_FOLDER)
        parent_id = self.ensure_folder(inbox_id, subfolder) if subfolder else inbox_id
        fid = self._next_id()
        self.nodes[fid] = _FakeNode(fid, parent_id, name, mime_type, content=content)
        return fid

    def active_file_paths(self, root_folder: str) -> dict[str, str]:
        """Return {drive_path_under_root: content} for all non-trashed files."""
        root_id = self.ensure_folder(None, root_folder)
        result: dict[str, str] = {}

        def walk(fid: str, prefix: str) -> None:
            for item in self.list_children(fid):
                rel = f"{prefix}/{item.name}" if prefix else item.name
                if item.mime_type == FOLDER_MIME:
                    walk(item.file_id, rel)
                else:
                    result[rel] = self.nodes[item.file_id].content

        walk(root_id, "")
        return result


class GoogleDriveSyncTests(unittest.TestCase):
    def test_unconfigured_returns_cleanly_without_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            repo, _ = _init_repo_with_origin(base)
            config = MemoryConfig(
                repo_dir=repo,
                state_dir=base / "state",
                archive_dir=base / "archive",
                nightly_time="02:00",
                google_account="robstrange@gmail.com",
                mcp_host="127.0.0.1",
                mcp_port=8765,
            )
            res = sync_gdrive(config)
            self.assertEqual(res.status, "unconfigured")
            self.assertIn("gdrive-auth", res.message or "")

    def test_account_mismatch_raises_without_syncing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            repo, _ = _init_repo_with_origin(base)
            config = MemoryConfig(
                repo_dir=repo,
                state_dir=base / "state",
                archive_dir=base / "archive",
                nightly_time="02:00",
                google_account="robstrange@gmail.com",
                mcp_host="127.0.0.1",
                mcp_port=8765,
            )
            wrong_backend = FakeDriveBackend(email="boycotthouse18@gmail.com")
            with self.assertRaises(DriveSyncError):
                sync_gdrive(config, backend=wrong_backend)
            self.assertEqual(wrong_backend.upsert_calls, 0)

    def test_collect_hot_layer_redacts_secrets_before_upload(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            for ns in NAMESPACES:
                for cat in ALL_CATEGORIES:
                    (repo / ns / cat).mkdir(parents=True, exist_ok=True)
            fake_gh = "ghp_" + "Z9y8X7w6V5u4T3s2R1q0P9o8N7m6L5k4"
            _write_doc(
                repo,
                "work/guidance/work-rules.md",
                "mem_work_rules",
                "Work Rules",
                f"Always use ProblemDetails. Never leak {fake_gh}.",
            )
            work_files, _ = collect_hot_layer_files(repo)
            uploaded_text, _ = work_files["guidance/work-rules.md"]
            self.assertIn("[REDACTED:GITHUB_TOKEN]", uploaded_text)
            self.assertNotIn(fake_gh, uploaded_text)

    def test_hot_layer_mirror_exclusion_incremental_skip_and_inbox_sweep(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            repo, origin = _init_repo_with_origin(base)
            state = base / "state"
            archive = base / "archive"
            archive.mkdir(parents=True, exist_ok=True)

            fake_gh = "ghp_" + "Z9y8X7w6V5u4T3s2R1q0P9o8N7m6L5k4"
            _write_doc(
                repo,
                "work/guidance/work-rules.md",
                "mem_work_rules",
                "Work Rules",
                "Always use ProblemDetails for API errors.",
            )
            _write_doc(
                repo,
                "personal/projects/home-lab.md",
                "mem_home_lab",
                "Home Lab",
                "Mac Mini tailnet setup.",
            )
            _write_doc(
                repo,
                "shared/guidance/protocol.md",
                "mem_proto",
                "Protocol",
                "Bootstrap at session start.",
            )
            # Superseded hot doc & cold transcript must NEVER sync to Drive
            _write_doc(
                repo,
                "work/decisions/old-choice.md",
                "mem_old_choice",
                "Old Choice",
                "Superseded text.",
                status="superseded",
                superseded_by="mem_new_choice",
            )
            _write_doc(
                repo,
                "personal/transcripts/2026/raw-chat.md",
                "mem_raw_tx",
                "Raw Transcript",
                "Sensitive raw transcript never synced to Drive.",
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

            backend = FakeDriveBackend(email="robstrange@gmail.com")
            backend.add_inbox_file(
                config.gdrive_root_folder,
                "Mobile Architecture Idea",
                f"namespace: work\ncategory: decisions\ntags: mobile, tailscale\n\n# Tailscale Direct\nUse tailscale serve on 8765. Token {fake_gh}.",
                mime_type=GDOC_MIME,
            )
            backend.add_inbox_file(
                config.gdrive_root_folder,
                "groceries.md",
                "Buy coffee beans and oats.",
                subfolder="personal",
            )

            index = HybridIndex(config.index_db_path, embedding_provider=NullEmbeddingProvider())
            try:
                res1 = sync_gdrive(config, backend=backend, index=index)
                self.assertEqual(res1.status, "ok")
                self.assertEqual(res1.hot_uploaded, 3)
                self.assertEqual(res1.hot_skipped, 0)
                self.assertEqual(res1.hot_removed, 0)
                self.assertEqual(res1.inbox_swept, 2)
                self.assertIsNotNone(res1.commit_sha)

                drive_files = backend.active_file_paths(config.gdrive_root_folder)
                self.assertIn(f"{WORK_MIRROR_FOLDER}/guidance/work-rules.md", drive_files)
                self.assertIn(f"{PERSONAL_SHARED_MIRROR_FOLDER}/personal/projects/home-lab.md", drive_files)
                self.assertIn(f"{PERSONAL_SHARED_MIRROR_FOLDER}/shared/guidance/protocol.md", drive_files)
                # Cold transcripts & superseded docs excluded
                self.assertFalse(any("raw-chat.md" in p for p in drive_files))
                self.assertFalse(any("old-choice.md" in p for p in drive_files))
                # Swept inbox note redacted secrets before staging to Git
                self.assertEqual(len(res1.inbox_paths), 2)
                staged_note = (repo / res1.inbox_paths[0]).read_text(encoding="utf-8")
                self.assertIn("[REDACTED:GITHUB_TOKEN]", staged_note)
                self.assertNotIn(fake_gh, staged_note)

                # Swept inbox files moved to Inbox/Processed/ and indexed + committed to origin
                self.assertIn(f"{INBOX_FOLDER}/{PROCESSED_FOLDER}/Mobile Architecture Idea", drive_files)
                self.assertIn(f"{INBOX_FOLDER}/{PROCESSED_FOLDER}/groceries.md", drive_files)
                self.assertTrue(validate_repo(repo).ok)
                self.assertEqual(scan_repo(repo), [])
                self.assertEqual(len(index.search("Tailscale Direct", namespaces=("work",))), 1)
                self.assertEqual(_git(repo, "rev-parse", "HEAD"), _git(origin, "rev-parse", "main"))

                # Second run: 0 uploads (hash skip), 0 inbox re-sweeps from Processed/
                upserts_before = backend.upsert_calls
                res2 = sync_gdrive(config, backend=backend, index=index)
                self.assertEqual(res2.hot_uploaded, 0)
                self.assertEqual(res2.hot_skipped, 3)
                self.assertEqual(res2.inbox_swept, 0)
                self.assertEqual(backend.upsert_calls, upserts_before)

                # Delete one local hot doc -> stale Drive file is trashed
                (repo / "personal/projects/home-lab.md").unlink()
                res3 = sync_gdrive(config, backend=backend, index=index)
                self.assertEqual(res3.hot_removed, 1)
                drive_files_after = backend.active_file_paths(config.gdrive_root_folder)
                self.assertNotIn(f"{PERSONAL_SHARED_MIRROR_FOLDER}/personal/projects/home-lab.md", drive_files_after)
            finally:
                index.close()


if __name__ == "__main__":
    unittest.main()
