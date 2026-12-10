"""Weekly 90-day cold transcript archiver moving raw transcripts out of Git."""

from __future__ import annotations

import datetime as dt
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import MemoryConfig, NAMESPACES
from .embeddings import create_embedding_provider
from .frontmatter import FrontmatterError, dump_frontmatter, parse_frontmatter
from .git_ops import has_remote, head_sha, is_git_repo, repo_lock, run_git
from .indexer import HybridIndex
from .redact import scan_repo
from .schema import validate_repo


class ArchiveError(RuntimeError):
    """Raised when cold transcript archiving fails validation or verification."""


@dataclass(frozen=True)
class ArchiveResult:
    """Summary of a cold transcript archiving pass."""

    scanned: int
    archived: int
    skipped_recent: int
    skipped_already_archived: int
    archived_paths: tuple[str, ...]
    commit_sha: str | None
    dry_run: bool


def _parse_iso_dt(value: Any) -> dt.datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    candidate = value.strip()
    if candidate.endswith("Z"):
        candidate = candidate[:-1] + "+00:00"
    try:
        parsed = dt.datetime.fromisoformat(candidate)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.timezone.utc)
    return parsed.astimezone(dt.timezone.utc)


def _atomic_write_text(target: Path, content: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp-", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def archive_old_transcripts(
    config: MemoryConfig,
    *,
    retention_days: int | None = None,
    now: dt.datetime | None = None,
    dry_run: bool = False,
    git_sync: bool = True,
    index: HybridIndex | None = None,
) -> ArchiveResult:
    """Move raw transcripts older than retention_days to archive_dir and leave Git stubs."""
    effective_days = (
        retention_days if retention_days is not None else config.transcript_retention_days
    )
    now_utc = (now or dt.datetime.now(dt.timezone.utc)).astimezone(dt.timezone.utc)
    now_iso = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
    today_str = now_utc.strftime("%Y-%m-%d")

    repo_root = config.repo_dir.resolve()
    archive_root = config.archive_dir.resolve()

    with repo_lock(config.lock_path):
        scanned = 0
        archived_paths: list[str] = []
        skipped_recent = 0
        skipped_already_archived = 0

        for ns in NAMESPACES:
            transcripts_dir = repo_root / ns / "transcripts"
            if not transcripts_dir.is_dir():
                continue
            for md_path in sorted(transcripts_dir.rglob("*.md")):
                scanned += 1
                rel_path = md_path.relative_to(repo_root).as_posix()
                raw_text = md_path.read_text(encoding="utf-8")
                try:
                    meta, _body = parse_frontmatter(raw_text)
                except FrontmatterError:
                    skipped_recent += 1
                    continue

                if str(meta.get("status") or "") == "archived":
                    skipped_already_archived += 1
                    continue

                doc_dt = _parse_iso_dt(meta.get("created_at")) or _parse_iso_dt(
                    meta.get("updated_at")
                )
                if doc_dt is None or (now_utc - doc_dt).days < effective_days:
                    skipped_recent += 1
                    continue

                archive_target = (archive_root / rel_path).resolve()
                if not archive_target.is_relative_to(archive_root):
                    raise ArchiveError(f"Unsafe archive target path: {archive_target}")

                if not dry_run:
                    _atomic_write_text(archive_target, raw_text)
                    if not archive_target.is_file() or archive_target.stat().st_size == 0:
                        raise ArchiveError(
                            f"Archive verification failed for {archive_target}"
                        )

                    stub_meta: dict[str, Any] = {
                        "id": meta["id"],
                        "title": meta["title"],
                        "namespace": ns,
                        "tier": "cold",
                        "category": "transcripts",
                        "status": "archived",
                        "superseded_by": meta.get("superseded_by"),
                        "tags": meta.get("tags") if isinstance(meta.get("tags"), list) else [],
                        "created_at": meta["created_at"],
                        "updated_at": now_iso,
                        "sources": (
                            meta.get("sources") if isinstance(meta.get("sources"), list) else []
                        ),
                        "archive_path": rel_path,
                        "summary": meta["summary"],
                    }
                    stub_body = (
                        f"# {meta['title']}\n\n"
                        f"> **Archived Cold Transcript** — Moved out of Git on `{today_str}` "
                        f"under the `{effective_days}-day` transcript retention policy.\n\n"
                        f"- **Archive Path:** `{rel_path}`\n"
                        f"- **Summary:** {meta['summary']}\n"
                    )
                    md_path.write_text(dump_frontmatter(stub_meta, stub_body), encoding="utf-8")

                archived_paths.append(rel_path)

        commit_sha: str | None = None
        if archived_paths and not dry_run:
            val = validate_repo(repo_root)
            if not val.ok:
                raise ArchiveError(
                    "Post-archive validation failed: "
                    + "; ".join(f"{i.path}: {i.message}" for i in val.issues[:5])
                )
            secrets = scan_repo(repo_root)
            if secrets:
                raise ArchiveError(
                    f"Post-archive secret scan detected {len(secrets)} potential secret(s)."
                )

            owns_index = index is None
            active_index = index
            if active_index is None:
                provider = create_embedding_provider(config)
                active_index = HybridIndex(config.index_db_path, embedding_provider=provider)
            try:
                active_index.index_repo(repo_root, archive_dir=archive_root)
            finally:
                if owns_index and active_index is not None:
                    active_index.close()

            if git_sync and is_git_repo(repo_root):
                run_git(repo_root, ["add", "--", *archived_paths])
                run_git(
                    repo_root,
                    [
                        "commit",
                        "-m",
                        f"archive: move {len(archived_paths)} transcript(s) >{effective_days}d to cold archive",
                    ],
                )
                commit_sha = head_sha(repo_root)
                if has_remote(repo_root, "origin"):
                    run_git(repo_root, ["push", "origin", "main"])

        return ArchiveResult(
            scanned=scanned,
            archived=len(archived_paths),
            skipped_recent=skipped_recent,
            skipped_already_archived=skipped_already_archived,
            archived_paths=tuple(archived_paths),
            commit_sha=commit_sha,
            dry_run=dry_run,
        )
