"""Periodic Git synchronization and incremental hybrid re-indexing."""

from __future__ import annotations

from dataclasses import dataclass

from .config import MemoryConfig
from .embeddings import create_embedding_provider
from .git_ops import head_sha, is_git_repo, repo_lock, sync_main_with_origin
from .indexer import HybridIndex


@dataclass(frozen=True)
class SyncResult:
    """Summary of a periodic git sync + incremental re-index run."""

    pulled: bool
    pushed: bool
    head_before: str | None
    head_after: str | None
    indexed: int
    skipped: int
    deleted: int
    embeddings_computed: int
    embeddings_reused: int
    vec_backend: str
    warning: str | None = None


def sync_repo(
    config: MemoryConfig,
    *,
    push_ahead: bool = True,
    dry_run: bool = False,
    index: HybridIndex | None = None,
) -> SyncResult:
    """Pull merged changes (e.g. merged Lane B PRs) and incrementally re-index."""
    repo_root = config.repo_dir.resolve()
    with repo_lock(config.lock_path):
        pulled = False
        pushed = False
        head_before: str | None = None
        head_after: str | None = None
        warning: str | None = None

        if is_git_repo(repo_root):
            if dry_run:
                head_before = head_sha(repo_root)
                head_after = head_before
            else:
                git_res = sync_main_with_origin(repo_root, push_ahead=push_ahead)
                pulled = bool(git_res["pulled"])
                pushed = bool(git_res["pushed"])
                head_before = git_res["head_before"]
                head_after = git_res["head_after"]
                warning = git_res["warning"]

        if dry_run:
            return SyncResult(
                pulled=pulled,
                pushed=pushed,
                head_before=head_before,
                head_after=head_after,
                indexed=0,
                skipped=0,
                deleted=0,
                embeddings_computed=0,
                embeddings_reused=0,
                vec_backend="dry-run",
                warning=warning,
            )

        owns_index = index is None
        active_index = index
        if active_index is None:
            provider = create_embedding_provider(config)
            active_index = HybridIndex(config.index_db_path, embedding_provider=provider)
        try:
            stats = active_index.index_repo(repo_root, archive_dir=config.archive_dir)
        finally:
            if owns_index and active_index is not None:
                active_index.close()

        return SyncResult(
            pulled=pulled,
            pushed=pushed,
            head_before=head_before,
            head_after=head_after,
            indexed=stats.indexed,
            skipped=stats.skipped,
            deleted=stats.deleted,
            embeddings_computed=stats.embeddings_computed,
            embeddings_reused=stats.embeddings_reused,
            vec_backend=stats.vec_backend,
            warning=warning,
        )
