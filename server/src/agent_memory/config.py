"""Configuration constants and environment loading for Central Agent Memory."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

NAMESPACES: tuple[str, ...] = ("shared", "personal", "work")
HOT_CATEGORIES: tuple[str, ...] = ("guidance", "people", "projects", "decisions")
COLD_CATEGORIES: tuple[str, ...] = ("journal", "meetings", "research", "transcripts")
ALL_CATEGORIES: tuple[str, ...] = HOT_CATEGORIES + COLD_CATEGORIES
STATUSES: tuple[str, ...] = ("active", "superseded", "archived")
CONFIDENCE_LEVELS: tuple[str, ...] = ("high", "medium", "low")

SCOPE_READ_MAP: dict[str, tuple[str, ...]] = {
    "work": ("work", "shared"),
    "personal": ("personal", "shared"),
    "all": ("work", "personal", "shared"),
}


def _load_dotenv(dotenv_path: Path) -> dict[str, str]:
    """Parse a simple .env file without requiring third-party packages."""
    values: dict[str, str] = {}
    if not dotenv_path.is_file():
        return values

    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, raw_val = line.split("=", 1)
        key = key.strip()
        val = raw_val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
            val = val[1:-1]
        values[key] = val
    return values


@dataclass(frozen=True)
class MemoryConfig:
    """Resolved runtime paths and operational settings."""

    repo_dir: Path
    state_dir: Path
    archive_dir: Path
    nightly_time: str
    google_account: str
    mcp_host: str
    mcp_port: int

    @classmethod
    def from_env(cls, repo_dir: Path | None = None) -> "MemoryConfig":
        """Load configuration from .env (if present) and process environment."""
        base_repo = repo_dir or Path(
            os.environ.get("AGENT_MEMORY_REPO_DIR", "/Users/robai/Documents/Agent Memory")
        )
        dotenv_vals = _load_dotenv(base_repo / ".env")

        def get(key: str, default: str) -> str:
            return os.environ.get(key) or dotenv_vals.get(key) or default

        resolved_repo = Path(get("AGENT_MEMORY_REPO_DIR", str(base_repo))).expanduser()
        return cls(
            repo_dir=resolved_repo,
            state_dir=Path(
                get("AGENT_MEMORY_STATE_DIR", "/Users/robai/.agent-memory-state")
            ).expanduser(),
            archive_dir=Path(
                get("AGENT_MEMORY_ARCHIVE_DIR", "/Users/robai/agent-memory-archive")
            ).expanduser(),
            nightly_time=get("AGENT_MEMORY_NIGHTLY_TIME", "02:00"),
            google_account=get("AGENT_MEMORY_GOOGLE_ACCOUNT", "robstrange@gmail.com"),
            mcp_host=get("MCP_HOST", "127.0.0.1"),
            mcp_port=int(get("MCP_PORT", "8765")),
        )
