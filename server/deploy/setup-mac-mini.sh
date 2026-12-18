#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
SERVER_DIR="${REPO_DIR}/server"
STATE_DIR="${AGENT_MEMORY_STATE_DIR:-/Users/robai/.agent-memory-state}"
ARCHIVE_DIR="${AGENT_MEMORY_ARCHIVE_DIR:-/Users/robai/agent-memory-archive}"
PLIST_TEMPLATE="${SCRIPT_DIR}/com.agentmemory.mcp.plist.template"
PLIST_DEST="${HOME}/Library/LaunchAgents/com.agentmemory.mcp.plist"

echo "Setting up Central Agent Memory in: ${REPO_DIR}"

mkdir -p "${STATE_DIR}" "${ARCHIVE_DIR}" "${HOME}/Library/LaunchAgents"

if ! command -v uv >/dev/null 2>&1; then
  echo "ERROR: 'uv' is required on the Mac Mini. Install via: brew install uv" >&2
  exit 1
fi

echo "Installing Python server dependencies with uv..."
(cd "${SERVER_DIR}" && uv sync --extra server)

ENV_FILE="${REPO_DIR}/.env"
if [ ! -f "${ENV_FILE}" ]; then
  echo "Creating ${ENV_FILE} from .env.example with fresh Bearer tokens..."
  cp "${REPO_DIR}/.env.example" "${ENV_FILE}"
else
  echo "Updating ${ENV_FILE} (preserving existing values, filling missing keys)..."
fi

PYTHONPATH="${SERVER_DIR}/src" "${SERVER_DIR}/.venv/bin/python" - "${ENV_FILE}" "${REPO_DIR}/.env.example" "${REPO_DIR}" "${STATE_DIR}" "${ARCHIVE_DIR}" <<'PYEOF'
import sys
from pathlib import Path
from agent_memory.auth import generate_tokens
from agent_memory.config import _load_dotenv

env_path = Path(sys.argv[1])
example_path = Path(sys.argv[2])
repo_dir, state_dir, archive_dir = sys.argv[3], sys.argv[4], sys.argv[5]

existing = _load_dotenv(env_path)
fresh_tokens = generate_tokens()
defaults = {
    "AGENT_MEMORY_REPO_DIR": repo_dir,
    "AGENT_MEMORY_STATE_DIR": state_dir,
    "AGENT_MEMORY_ARCHIVE_DIR": archive_dir,
    "AGENT_MEMORY_NIGHTLY_TIME": "02:00",
    "AGENT_MEMORY_GOOGLE_ACCOUNT": "robstrange@gmail.com",
    "AGENT_MEMORY_GDRIVE_ROOT_FOLDER": "Agent Memory",
    "AGENT_MEMORY_GDRIVE_CLIENT_SECRET": f"{state_dir}/gdrive-client-secret.json",
    "AGENT_MEMORY_GDRIVE_TOKEN": f"{state_dir}/gdrive-token.json",
    "GEMINI_CONSOLIDATION_MODEL": "gemini-3.5-flash",
    "AGENT_MEMORY_TRANSCRIPT_RETENTION_DAYS": "90",
    "MCP_TOKEN_WORK": fresh_tokens["MCP_TOKEN_WORK"],
    "MCP_TOKEN_PERSONAL": fresh_tokens["MCP_TOKEN_PERSONAL"],
    "MCP_TOKEN_ALL": fresh_tokens["MCP_TOKEN_ALL"],
    "MCP_HOST": "127.0.0.1",
    "MCP_PORT": "8765",
}

template_lines = (
    example_path.read_text(encoding="utf-8").splitlines()
    if example_path.is_file()
    else [f'{k}="{v}"' for k, v in defaults.items()]
)

seen_keys: set[str] = set()
out_lines: list[str] = []
added_tokens = False

for raw_line in template_lines:
    stripped = raw_line.strip()
    if not stripped or stripped.startswith("#") or "=" not in stripped:
        out_lines.append(raw_line)
        continue
    key, _ = stripped.split("=", 1)
    key = key.strip()
    seen_keys.add(key)
    cur_val = existing.get(key, "")
    if cur_val:
        val = cur_val
    elif key in defaults:
        val = defaults[key]
        if key.startswith("MCP_TOKEN_"):
            added_tokens = True
    else:
        val = ""
    escaped = val.replace('"', '\\"')
    out_lines.append(f'{key}="{escaped}"')

for key, val in existing.items():
    if key not in seen_keys and val:
        escaped = val.replace('"', '\\"')
        out_lines.append(f'{key}="{escaped}"')

env_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
if added_tokens:
    print("Generated missing scoped MCP_TOKEN_* entries in .env.")
if not existing.get("GEMINI_API_KEY"):
    print("NOTE: Add GEMINI_API_KEY in .env for vector embeddings.")
PYEOF
chmod 600 "${ENV_FILE}"

echo "Building initial hybrid SQLite index..."
PYTHONPATH="${SERVER_DIR}/src" "${SERVER_DIR}/.venv/bin/python" -m agent_memory.cli index "${REPO_DIR}"

echo "Installing launchd daemons in ${HOME}/Library/LaunchAgents..."
PYTHONPATH="${SERVER_DIR}/src" "${SERVER_DIR}/.venv/bin/python" - "${SCRIPT_DIR}" "${HOME}/Library/LaunchAgents" "${SERVER_DIR}/.venv/bin/python" "${REPO_DIR}" "${STATE_DIR}" <<'PYEOF'
import sys
from pathlib import Path
from agent_memory.config import MemoryConfig

script_dir, launch_dir, python_bin, repo_dir, state_dir = sys.argv[1:]
cfg = MemoryConfig.from_env(repo_dir=Path(repo_dir))
nightly_hour, nightly_minute = cfg.nightly_hour_minute

templates = [
    ("com.agentmemory.mcp.plist.template", "com.agentmemory.mcp.plist"),
    ("com.agentmemory.sync.plist.template", "com.agentmemory.sync.plist"),
    ("com.agentmemory.consolidate.plist.template", "com.agentmemory.consolidate.plist"),
    ("com.agentmemory.archive.plist.template", "com.agentmemory.archive.plist"),
    ("com.agentmemory.gdrive.plist.template", "com.agentmemory.gdrive.plist"),
]

for src_name, dest_name in templates:
    content = (Path(script_dir) / src_name).read_text(encoding="utf-8")
    content = (
        content.replace("__PYTHON_BIN__", python_bin)
        .replace("__REPO_DIR__", repo_dir)
        .replace("__STATE_DIR__", state_dir)
        .replace("__NIGHTLY_HOUR__", str(nightly_hour))
        .replace("__NIGHTLY_MINUTE__", str(nightly_minute))
    )
    (Path(launch_dir) / dest_name).write_text(content, encoding="utf-8")
PYEOF

for LABEL in com.agentmemory.mcp com.agentmemory.sync com.agentmemory.consolidate com.agentmemory.archive com.agentmemory.gdrive; do
  PLIST_FILE="${HOME}/Library/LaunchAgents/${LABEL}.plist"
  launchctl bootout "gui/$(id -u)" "${PLIST_FILE}" >/dev/null 2>&1 || true
  launchctl bootstrap "gui/$(id -u)" "${PLIST_FILE}"
done

echo ""
echo "Setup complete! Next steps:"
echo "  1. Add GEMINI_API_KEY=\"...\" to \"${ENV_FILE}\" and restart the service:"
echo "     launchctl kickstart -k gui/$(id -u)/com.agentmemory.mcp"
echo "  2. Verify local health:"
echo "     curl http://127.0.0.1:8765/health"
echo "  3. Expose privately on your tailnet (zero public ports):"
echo "     tailscale serve --bg http://127.0.0.1:8765"
