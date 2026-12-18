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
    gemini_api_key: str = ""
    embedding_model: str = "gemini-embedding-001"
    embedding_dim: int = 768
    consolidation_model: str = "gemini-3.5-flash"
    transcript_retention_days: int = 90
    mcp_token_work: str = ""
    mcp_token_personal: str = ""
    mcp_token_all: str = ""
    gdrive_root_folder: str = "Agent Memory"
    gdrive_client_secret_path: Path | None = None
    gdrive_token_path: Path | None = None

    @property
    def nightly_hour_minute(self) -> tuple[int, int]:
        """Parse nightly_time ('HH:MM') into (hour, minute), falling back to (2, 0)."""
        raw = (self.nightly_time or "").strip()
        if ":" in raw:
            parts = raw.split(":", 1)
            try:
                hour = int(parts[0])
                minute = int(parts[1])
                if 0 <= hour <= 23 and 0 <= minute <= 59:
                    return hour, minute
            except ValueError:
                pass
        return 2, 0

    @property
    def index_db_path(self) -> Path:
        return self.state_dir / "memory-index.db"

    @property
    def lock_path(self) -> Path:
        return self.state_dir / "repo.lock"

    @property
    def resolved_gdrive_client_secret_path(self) -> Path:
        return self.gdrive_client_secret_path or (self.state_dir / "gdrive-client-secret.json")

    @property
    def resolved_gdrive_token_path(self) -> Path:
        return self.gdrive_token_path or (self.state_dir / "gdrive-token.json")

    @classmethod
    def from_env(cls, repo_dir: Path | None = None) -> "MemoryConfig":
        """Load configuration from .env (if present) and process environment."""
        base_repo = repo_dir or Path(
            os.environ.get("AGENT_MEMORY_REPO_DIR", "/Users/robai/Documents/Agent Memory")
        )
        dotenv_vals = _load_dotenv(base_repo / ".env")

        def get(key: str, default: str = "") -> str:
            if key in os.environ and os.environ[key] != "":
                return os.environ[key]
            if key in dotenv_vals and dotenv_vals[key] != "":
                return dotenv_vals[key]
            return default

        resolved_repo = Path(get("AGENT_MEMORY_REPO_DIR", str(base_repo))).expanduser()
        raw_secret = get("AGENT_MEMORY_GDRIVE_CLIENT_SECRET", "")
        raw_token = get("AGENT_MEMORY_GDRIVE_TOKEN", "")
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
            gemini_api_key=get("GEMINI_API_KEY", ""),
            embedding_model=get("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001"),
            embedding_dim=int(get("GEMINI_EMBEDDING_DIM", "768")),
            consolidation_model=get("GEMINI_CONSOLIDATION_MODEL", "gemini-3.5-flash"),
            transcript_retention_days=int(get("AGENT_MEMORY_TRANSCRIPT_RETENTION_DAYS", "90")),
            mcp_token_work=get("MCP_TOKEN_WORK", ""),
            mcp_token_personal=get("MCP_TOKEN_PERSONAL", ""),
            mcp_token_all=get("MCP_TOKEN_ALL", ""),
            gdrive_root_folder=get("AGENT_MEMORY_GDRIVE_ROOT_FOLDER", "Agent Memory"),
            gdrive_client_secret_path=Path(raw_secret).expanduser() if raw_secret else None,
            gdrive_token_path=Path(raw_token).expanduser() if raw_token else None,
        )
