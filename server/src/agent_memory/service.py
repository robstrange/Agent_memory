"""Core MemoryService implementing scoped read/write operations and live indexing."""

from __future__ import annotations

import contextlib
import datetime as dt
import fcntl
import logging
import re
import subprocess
import threading
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterator

from .config import (
    ALL_CATEGORIES,
    CONFIDENCE_LEVELS,
    MemoryConfig,
    NAMESPACES,
    SCOPE_READ_MAP,
)
from .frontmatter import FrontmatterError, dump_frontmatter, parse_frontmatter
from .indexer import HybridIndex
from .redact import redact_text

LOGGER = logging.getLogger(__name__)
SAFE_CLIENT_RE = re.compile(r"[^a-z0-9-]+")


class ScopeViolationError(PermissionError):
    """Raised when a caller attempts to access an out-of-scope namespace."""


class MemoryNotFoundError(FileNotFoundError):
    """Raised when a requested memory document cannot be found."""


class MemoryService:
    """Scoped memory operations backed by the local Git working tree and HybridIndex."""

    def __init__(
        self,
        config: MemoryConfig,
        index: HybridIndex,
        git_sync: bool = True,
    ) -> None:
        self.config = config
        self.index = index
        self.git_sync = git_sync
        self._git_threads_lock = threading.Lock()

    @contextlib.contextmanager
    def _repo_lock(self) -> Iterator[None]:
        self.config.state_dir.mkdir(parents=True, exist_ok=True)
        lock_file = self.config.lock_path
        with lock_file.open("a+", encoding="utf-8") as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

    @staticmethod
    def _allowed_namespaces(scope: str) -> tuple[str, ...]:
        if scope not in SCOPE_READ_MAP:
            raise ValueError(f"Unknown scope {scope!r}. Expected one of {tuple(SCOPE_READ_MAP)}.")
        return SCOPE_READ_MAP[scope]

    def _resolve_read_namespaces(
        self,
        scope: str,
        requested: list[str] | None,
    ) -> tuple[str, ...]:
        allowed = self._allowed_namespaces(scope)
        if not requested:
            return allowed
        invalid = [ns for ns in requested if ns not in NAMESPACES]
        if invalid:
            raise ValueError(f"Invalid namespace(s): {invalid}")
        forbidden = [ns for ns in requested if ns not in allowed]
        if forbidden:
            raise ScopeViolationError(
                f"Scope {scope!r} cannot access namespace(s): {forbidden}"
            )
        return tuple(dict.fromkeys(requested))

    def _resolve_write_namespace(self, scope: str, namespace: str | None) -> str:
        allowed = self._allowed_namespaces(scope)
        if scope == "all":
            if not namespace:
                raise ValueError("Explicit 'namespace' ('work', 'personal', or 'shared') is required on /mcp/all.")
            if namespace not in NAMESPACES:
                raise ValueError(f"Invalid namespace {namespace!r}. Expected one of {NAMESPACES}.")
            return namespace

        resolved = namespace or scope
        if resolved not in NAMESPACES:
            raise ValueError(f"Invalid namespace {resolved!r}. Expected one of {NAMESPACES}.")
        if resolved not in allowed:
            raise ScopeViolationError(
                f"Scope {scope!r} cannot write to namespace {resolved!r}."
            )
        return resolved

    def _read_markdown_body(self, doc: dict[str, Any]) -> str:
        repo_root = self.config.repo_dir.resolve()
        if doc["status"] == "archived" and doc.get("archive_path"):
            archive_root = self.config.archive_dir.resolve()
            archive_target = (archive_root / str(doc["archive_path"])).resolve()
            if archive_target.is_relative_to(archive_root) and archive_target.is_file():
                raw = archive_target.read_text(encoding="utf-8")
                try:
                    _, body = parse_frontmatter(raw)
                    return body
                except FrontmatterError:
                    return raw

        repo_target = (repo_root / str(doc["path"])).resolve()
        if not repo_target.is_relative_to(repo_root) or not repo_target.is_file():
            raise MemoryNotFoundError(f"Memory file missing on disk: {doc['path']}")
        raw = repo_target.read_text(encoding="utf-8")
        try:
            _, body = parse_frontmatter(raw)
            return body
        except FrontmatterError:
            return raw

    def get_guidance(
        self,
        scope: str,
        topic: str | None = None,
        max_tokens: int = 2500,
    ) -> dict[str, Any]:
        """Return compact session-start guidance and active project summaries."""
        allowed = self._allowed_namespaces(scope)
        guidance_docs = self.index.list_docs(allowed, category="guidance", status="active")

        priority_paths = {
            "shared/guidance/agent-protocol.md": 0,
            "shared/guidance/identity.md": 1,
            "shared/guidance/communication-style.md": 2,
        }
        guidance_docs.sort(
            key=lambda d: (
                0 if d["namespace"] == "shared" else 1,
                priority_paths.get(d["path"], 100),
                d["path"],
            )
        )

        char_budget = max(800, max_tokens * 4)
        used_chars = 0
        core_guidance: list[dict[str, Any]] = []

        for doc in guidance_docs:
            try:
                body = self._read_markdown_body(doc).strip()
            except MemoryNotFoundError:
                continue
            remaining = char_budget - used_chars
            if remaining <= 200:
                break
            truncated = False
            if len(body) > remaining:
                body = body[: remaining - 24].rstrip() + "\n\n...[truncated]..."
                truncated = True
            used_chars += len(body)
            core_guidance.append(
                {
                    "doc_id": doc["doc_id"],
                    "path": doc["path"],
                    "namespace": doc["namespace"],
                    "title": doc["title"],
                    "content": body,
                    "truncated": truncated,
                }
            )

        project_docs = self.index.list_docs(allowed, category="projects", status="active")
        active_projects_summary = [
            {
                "doc_id": d["doc_id"],
                "path": d["path"],
                "namespace": d["namespace"],
                "title": d["title"],
                "summary": d["summary"],
            }
            for d in project_docs
        ]

        result: dict[str, Any] = {
            "active_scope": "+".join(allowed),
            "core_guidance": core_guidance,
            "active_projects_summary": active_projects_summary,
            "last_indexed_at": self.index.get_status().get("last_indexed_at"),
        }
        if topic and topic.strip():
            result["topic_matches"] = self.search_memory(
                scope=scope,
                query=topic.strip(),
                limit=4,
            )["hits"]
        return result

    def search_memory(
        self,
        scope: str,
        query: str,
        namespaces: list[str] | None = None,
        categories: list[str] | None = None,
        tier: str = "all",
        date_from: str | None = None,
        date_to: str | None = None,
        include_historical: bool = False,
        limit: int = 8,
    ) -> dict[str, Any]:
        """Hybrid keyword + semantic vector search within authorized namespaces."""
        resolved_ns = self._resolve_read_namespaces(scope, namespaces)
        hits = self.index.search(
            query=query,
            namespaces=resolved_ns,
            categories=categories,
            tier=tier,
            date_from=date_from,
            date_to=date_to,
            include_historical=include_historical,
            limit=limit,
        )
        return {
            "query": query,
            "searched_namespaces": list(resolved_ns),
            "count": len(hits),
            "hits": [asdict(h) for h in hits],
        }

    def read_memory(
        self,
        scope: str,
        doc_id_or_path: str,
        max_chars: int = 16000,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Read full Markdown document (including archived transcripts) if in scope."""
        allowed = self._allowed_namespaces(scope)
        doc = self.index.get_doc_by_id_or_path(doc_id_or_path)
        if doc is None:
            raise MemoryNotFoundError(f"Memory document not found: {doc_id_or_path!r}")
        if doc["namespace"] not in allowed:
            raise ScopeViolationError(
                f"Scope {scope!r} cannot read document in namespace {doc['namespace']!r}."
            )

        body = self._read_markdown_body(doc)
        total_chars = len(body)
        safe_offset = max(0, offset)
        safe_max = max(1, min(max_chars, 64000))
        chunk = body[safe_offset : safe_offset + safe_max]
        return {
            "doc_id": doc["doc_id"],
            "path": doc["path"],
            "title": doc["title"],
            "namespace": doc["namespace"],
            "tier": doc["tier"],
            "category": doc["category"],
            "status": doc["status"],
            "superseded_by": doc["superseded_by"],
            "summary": doc["summary"],
            "tags": doc["tags"],
            "created_at": doc["created_at"],
            "updated_at": doc["updated_at"],
            "archive_path": doc["archive_path"],
            "offset": safe_offset,
            "total_chars": total_chars,
            "has_more": (safe_offset + len(chunk)) < total_chars,
            "content": chunk,
        }

    def _git_commit_and_push(self, rel_path: str, entry_id: str) -> None:
        repo_dir = self.config.repo_dir.resolve()
        if not (repo_dir / ".git").exists():
            return
        with self._git_threads_lock, self._repo_lock():
            try:
                subprocess.run(
                    ["git", "-C", str(repo_dir), "add", "--", rel_path],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                subprocess.run(
                    ["git", "-C", str(repo_dir), "commit", "-m", f"inbox: log {entry_id}"],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                subprocess.run(
                    ["git", "-C", str(repo_dir), "push", "origin", "main"],
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
            except Exception as exc:
                LOGGER.warning("Background git sync skipped/failed for %s: %s", rel_path, exc)

    def log_memory(
        self,
        scope: str,
        content: str,
        title: str,
        namespace: str | None = None,
        suggested_category: str = "journal",
        tags: list[str] | None = None,
        is_transcript: bool = False,
        source_client: str = "mcp",
        confidence: str = "high",
    ) -> dict[str, Any]:
        """Redact, stage into inbox/YYYY-MM-DD/, index immediately, and sync to Git."""
        if not content or not content.strip():
            raise ValueError("'content' must not be empty.")
        if not title or not title.strip():
            raise ValueError("'title' must not be empty.")
        if suggested_category not in ALL_CATEGORIES:
            raise ValueError(
                f"Invalid suggested_category {suggested_category!r}. Expected one of {ALL_CATEGORIES}."
            )
        if confidence not in CONFIDENCE_LEVELS:
            raise ValueError(
                f"Invalid confidence {confidence!r}. Expected one of {CONFIDENCE_LEVELS}."
            )

        target_ns = self._resolve_write_namespace(scope, namespace)
        redacted_body, body_findings = redact_text(content)
        redacted_title, title_findings = redact_text(title.strip())
        redactions = [f.rule for f in [*title_findings, *body_findings]]

        now = dt.datetime.now(dt.timezone.utc)
        date_str = now.strftime("%Y-%m-%d")
        time_str = now.strftime("%H%M%S")
        short_hex = uuid.uuid4().hex[:4]
        client_slug = SAFE_CLIENT_RE.sub("-", source_client.lower()).strip("-") or "mcp"
        entry_id = f"inb_{now.strftime('%Y%m%d_%H%M%S')}_{short_hex}"

        meta: dict[str, Any] = {
            "id": entry_id,
            "title": redacted_title,
            "namespace": target_ns,
            "suggested_category": suggested_category,
            "source_client": source_client,
            "captured_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "confidence": confidence,
            "is_transcript": bool(is_transcript),
        }
        if tags:
            meta["tags"] = [str(t) for t in tags]

        repo_root = self.config.repo_dir.resolve()
        with self._repo_lock():
            inbox_dir = repo_root / "inbox" / date_str
            inbox_dir.mkdir(parents=True, exist_ok=True)
            target_path = inbox_dir / f"{time_str}-{client_slug}-{short_hex}.md"
            target_path.write_text(dump_frontmatter(meta, redacted_body), encoding="utf-8")
            self.index.index_file(
                target_path,
                repo_root=repo_root,
                archive_dir=self.config.archive_dir,
            )

        rel_path = target_path.relative_to(repo_root).as_posix()
        if self.git_sync:
            thread = threading.Thread(
                target=self._git_commit_and_push,
                args=(rel_path, entry_id),
                daemon=True,
            )
            thread.start()

        return {
            "inbox_id": entry_id,
            "inbox_path": rel_path,
            "namespace": target_ns,
            "redactions_applied": redactions,
            "indexed_immediately": True,
            "queued_for_nightly_consolidation": True,
        }

    def list_recent(
        self,
        scope: str,
        days: int = 7,
        include_inbox: bool = True,
        limit: int = 20,
    ) -> dict[str, Any]:
        """List recent canonical and inbox entries in scope."""
        allowed = self._allowed_namespaces(scope)
        items = self.index.list_recent(
            namespaces=allowed,
            days=days,
            include_inbox=include_inbox,
            limit=limit,
        )
        return {
            "active_scope": "+".join(allowed),
            "count": len(items),
            "items": items,
        }
