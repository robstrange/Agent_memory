"""Shared Git, GitHub CLI, and repository file-lock utilities."""

from __future__ import annotations

import contextlib
import fcntl
import subprocess
from pathlib import Path
from typing import Any, Iterator


class GitError(RuntimeError):
    """Raised when a git or gh CLI invocation fails."""


@contextlib.contextmanager
def repo_lock(lock_path: Path) -> Iterator[None]:
    """Acquire an exclusive advisory lock on lock_path across processes."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def run_git(
    repo_dir: Path,
    args: list[str],
    *,
    check: bool = True,
    timeout: int = 60,
) -> subprocess.CompletedProcess[str]:
    """Execute a git command targeting repo_dir."""
    proc = subprocess.run(
        ["git", "-C", str(repo_dir), *args],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if check and proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        raise GitError(f"git {' '.join(args)} failed ({proc.returncode}): {detail}")
    return proc


def run_gh(
    repo_dir: Path,
    args: list[str],
    *,
    check: bool = True,
    timeout: int = 60,
) -> subprocess.CompletedProcess[str]:
    """Execute a GitHub CLI (gh) command inside repo_dir."""
    proc = subprocess.run(
        ["gh", *args],
        cwd=str(repo_dir),
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if check and proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        raise GitError(f"gh {' '.join(args)} failed ({proc.returncode}): {detail}")
    return proc


def is_git_repo(repo_dir: Path) -> bool:
    """Return True if repo_dir is a git repository worktree."""
    return (repo_dir / ".git").exists()


def current_branch(repo_dir: Path) -> str:
    """Return the currently checked-out branch name (or HEAD if detached)."""
    return run_git(repo_dir, ["rev-parse", "--abbrev-ref", "HEAD"]).stdout.strip()


def head_sha(repo_dir: Path) -> str:
    """Return the current HEAD commit SHA."""
    return run_git(repo_dir, ["rev-parse", "HEAD"]).stdout.strip()


def working_tree_dirty(repo_dir: Path) -> bool:
    """Return True if git status --porcelain reports uncommitted or untracked changes."""
    proc = run_git(repo_dir, ["status", "--porcelain"])
    return bool(proc.stdout.strip())


def has_remote(repo_dir: Path, remote: str = "origin") -> bool:
    """Return True if the named git remote is configured."""
    proc = run_git(repo_dir, ["remote"], check=False)
    if proc.returncode != 0:
        return False
    remotes = {line.strip() for line in proc.stdout.splitlines() if line.strip()}
    return remote in remotes


def ahead_behind(
    repo_dir: Path,
    remote: str = "origin",
    branch: str = "main",
) -> tuple[int, int]:
    """Return (ahead, behind) commit counts relative to remote/branch."""
    proc = run_git(
        repo_dir,
        ["rev-list", "--left-right", "--count", f"HEAD...{remote}/{branch}"],
        check=False,
    )
    if proc.returncode != 0:
        return 0, 0
    parts = proc.stdout.strip().split()
    if len(parts) != 2:
        return 0, 0
    try:
        return int(parts[0]), int(parts[1])
    except ValueError:
        return 0, 0


def sync_main_with_origin(repo_dir: Path, *, push_ahead: bool = True) -> dict[str, Any]:
    """Safely fetch/pull origin/main (and optionally push ahead commits) when clean on main."""
    repo_dir = repo_dir.resolve()
    if not is_git_repo(repo_dir):
        return {
            "pulled": False,
            "pushed": False,
            "head_before": None,
            "head_after": None,
            "warning": "Not a git repository.",
        }

    head_before = head_sha(repo_dir)
    branch = current_branch(repo_dir)
    if branch != "main":
        return {
            "pulled": False,
            "pushed": False,
            "head_before": head_before,
            "head_after": head_before,
            "warning": f"Skipped git sync: current branch is {branch!r}, expected 'main'.",
        }

    if working_tree_dirty(repo_dir):
        return {
            "pulled": False,
            "pushed": False,
            "head_before": head_before,
            "head_after": head_before,
            "warning": "Skipped git sync: working tree has uncommitted changes.",
        }

    if not has_remote(repo_dir, "origin"):
        return {
            "pulled": False,
            "pushed": False,
            "head_before": head_before,
            "head_after": head_before,
            "warning": None,
        }

    fetch_proc = run_git(repo_dir, ["fetch", "origin", "main"], check=False)
    if fetch_proc.returncode != 0:
        detail = (fetch_proc.stderr or fetch_proc.stdout).strip()
        return {
            "pulled": False,
            "pushed": False,
            "head_before": head_before,
            "head_after": head_before,
            "warning": f"git fetch origin main failed: {detail}",
        }

    ahead, behind = ahead_behind(repo_dir, remote="origin", branch="main")
    pulled = False
    pushed = False
    warning: str | None = None

    if behind > 0 and ahead == 0:
        pull_proc = run_git(repo_dir, ["pull", "--ff-only", "origin", "main"], check=False)
        if pull_proc.returncode == 0:
            pulled = True
        else:
            warning = f"git pull --ff-only failed: {(pull_proc.stderr or pull_proc.stdout).strip()}"
    elif behind > 0 and ahead > 0:
        rebase_proc = run_git(repo_dir, ["pull", "--rebase", "origin", "main"], check=False)
        if rebase_proc.returncode == 0:
            pulled = True
        else:
            run_git(repo_dir, ["rebase", "--abort"], check=False)
            warning = (
                "git pull --rebase failed and was aborted: "
                f"{(rebase_proc.stderr or rebase_proc.stdout).strip()}"
            )

    if warning is None and push_ahead:
        ahead_after, _ = ahead_behind(repo_dir, remote="origin", branch="main")
        if ahead_after > 0:
            push_proc = run_git(repo_dir, ["push", "origin", "main"], check=False)
            if push_proc.returncode == 0:
                pushed = True
            else:
                warning = f"git push origin main failed: {(push_proc.stderr or push_proc.stdout).strip()}"

    return {
        "pulled": pulled,
        "pushed": pushed,
        "head_before": head_before,
        "head_after": head_sha(repo_dir),
        "warning": warning,
    }
