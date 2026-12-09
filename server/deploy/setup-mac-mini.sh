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
  PYTHONPATH="${SERVER_DIR}/src" "${SERVER_DIR}/.venv/bin/python" - "${ENV_FILE}" "${REPO_DIR}" "${STATE_DIR}" "${ARCHIVE_DIR}" <<'PYEOF'
import sys
from pathlib import Path
from agent_memory.auth import generate_tokens

env_path = Path(sys.argv[1])
repo_dir, state_dir, archive_dir = sys.argv[2], sys.argv[3], sys.argv[4]
tokens = generate_tokens()

lines = []
for line in env_path.read_text(encoding="utf-8").splitlines():
    if line.startswith("AGENT_MEMORY_REPO_DIR="):
        lines.append(f'AGENT_MEMORY_REPO_DIR="{repo_dir}"')
    elif line.startswith("AGENT_MEMORY_STATE_DIR="):
        lines.append(f'AGENT_MEMORY_STATE_DIR="{state_dir}"')
    elif line.startswith("AGENT_MEMORY_ARCHIVE_DIR="):
        lines.append(f'AGENT_MEMORY_ARCHIVE_DIR="{archive_dir}"')
    elif line.startswith("MCP_TOKEN_WORK="):
        lines.append(f'MCP_TOKEN_WORK="{tokens["MCP_TOKEN_WORK"]}"')
    elif line.startswith("MCP_TOKEN_PERSONAL="):
        lines.append(f'MCP_TOKEN_PERSONAL="{tokens["MCP_TOKEN_PERSONAL"]}"')
    elif line.startswith("MCP_TOKEN_ALL="):
        lines.append(f'MCP_TOKEN_ALL="{tokens["MCP_TOKEN_ALL"]}"')
    else:
        lines.append(line)

env_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
PYEOF
  chmod 600 "${ENV_FILE}"
  echo "Created ${ENV_FILE} (chmod 600). Add your GEMINI_API_KEY in ${ENV_FILE} for vector embeddings."
else
  chmod 600 "${ENV_FILE}"
  echo "Using existing ${ENV_FILE}"
fi

echo "Building initial hybrid SQLite index..."
PYTHONPATH="${SERVER_DIR}/src" "${SERVER_DIR}/.venv/bin/python" -m agent_memory.cli index "${REPO_DIR}"

echo "Installing launchd daemon at ${PLIST_DEST}..."
"${SERVER_DIR}/.venv/bin/python" - "${PLIST_TEMPLATE}" "${PLIST_DEST}" "${SERVER_DIR}/.venv/bin/python" "${REPO_DIR}" "${STATE_DIR}" <<'PYEOF'
import sys
from pathlib import Path

template_path, dest_path, python_bin, repo_dir, state_dir = sys.argv[1:]
content = Path(template_path).read_text(encoding="utf-8")
content = (
    content.replace("__PYTHON_BIN__", python_bin)
    .replace("__REPO_DIR__", repo_dir)
    .replace("__STATE_DIR__", state_dir)
)
Path(dest_path).write_text(content, encoding="utf-8")
PYEOF

launchctl bootout "gui/$(id -u)" "${PLIST_DEST}" >/dev/null 2>&1 || true
launchctl bootstrap "gui/$(id -u)" "${PLIST_DEST}"

echo ""
echo "Setup complete! Next steps:"
echo "  1. Add GEMINI_API_KEY=\"...\" to \"${ENV_FILE}\" and restart the service:"
echo "     launchctl kickstart -k gui/$(id -u)/com.agentmemory.mcp"
echo "  2. Verify local health:"
echo "     curl http://127.0.0.1:8765/health"
echo "  3. Expose privately on your tailnet (zero public ports):"
echo "     tailscale serve --bg http://127.0.0.1:8765"
