# Multi-Device Client Onboarding & Google Drive Setup

All memory endpoints run privately over your Tailscale tailnet (`https://robs-mac-mini.tail229679.ts.net`) with zero public exposure and strict per-scope Bearer tokens stored in `/Users/robai/Documents/Agent Memory/.env`:

- `/mcp/work` (`MCP_TOKEN_WORK`) -> `work` + `shared`
- `/mcp/personal` (`MCP_TOKEN_PERSONAL`) -> `personal` + `shared`
- `/mcp/all` (`MCP_TOKEN_ALL`) -> `work` + `personal` + `shared`

## 1. Desktop MCP Clients & Hermes (`scripts/setup_client.py`)

`scripts/setup_client.py` defaults to **dry-run** mode and masks Bearer tokens. Pass `--apply` to write local config files (with timestamped `.bak` backups and `chmod 600`) or register via CLI, and `--verify` to test live MCP `tools/list`.

```bash
# Preview all client configs for work scope over Tailscale
"/Users/robai/Documents/Agent Memory/server/.venv/bin/python" "/Users/robai/Documents/Agent Memory/scripts/setup_client.py" --client all --scope work --verify

# Configure Antigravity (~/.gemini/config/mcp_config.json)
"/Users/robai/Documents/Agent Memory/server/.venv/bin/python" "/Users/robai/Documents/Agent Memory/scripts/setup_client.py" --client antigravity --scope work --apply --verify

# Configure Claude Code & Codex CLI
"/Users/robai/Documents/Agent Memory/server/.venv/bin/python" "/Users/robai/Documents/Agent Memory/scripts/setup_client.py" --client claude-code --scope work --apply
"/Users/robai/Documents/Agent Memory/server/.venv/bin/python" "/Users/robai/Documents/Agent Memory/scripts/setup_client.py" --client codex --scope work --apply

# Configure Cursor (~/.cursor/mcp.json)
"/Users/robai/Documents/Agent Memory/server/.venv/bin/python" "/Users/robai/Documents/Agent Memory/scripts/setup_client.py" --client cursor --scope work --apply

# Configure Hermes (~/.hermes/config.yaml) on Mac Mini localhost with full scope
"/Users/robai/Documents/Agent Memory/server/.venv/bin/python" "/Users/robai/Documents/Agent Memory/scripts/setup_client.py" --client hermes --scope all --local --apply
```

> Note: Codex stores only the environment variable name (`MCP_TOKEN_WORK`, `MCP_TOKEN_PERSONAL`, or `MCP_TOKEN_ALL`), so export that variable in your shell profile (`~/.zshrc`) on devices running Codex.

## 2. Google Drive Hot-Layer Mirror & Inbox Sweep (`robstrange@gmail.com`)

Google Drive sync mirrors **only active Hot-layer documents** (`guidance/`, `people/`, `projects/`, `decisions/`) and sweeps mobile captures from `Agent Memory/Inbox/`. Raw cold transcripts never sync to Drive.

1. In Google Cloud Console, enable the **Google Drive API** and create an **OAuth client ID** (`Desktop app`).
2. Download the JSON file to `/Users/robai/.agent-memory-state/gdrive-client-secret.json` (`chmod 600`).
3. Run interactive OAuth once on the Mac Mini (verifies `robstrange@gmail.com` before saving `/Users/robai/.agent-memory-state/gdrive-token.json`):

```bash
"/Users/robai/Documents/Agent Memory/server/.venv/bin/python" -m agent_memory.cli gdrive-auth "/Users/robai/Documents/Agent Memory"
"/Users/robai/Documents/Agent Memory/server/.venv/bin/python" -m agent_memory.cli gdrive-sync "/Users/robai/Documents/Agent Memory"
```

Once authenticated, `com.agentmemory.gdrive` runs automatically every 15 minutes via `launchd`:
- `Agent Memory/Work (Hot Layer)/` <- `work/{guidance,people,projects,decisions}/`
- `Agent Memory/Personal & Shared (Hot Layer)/{personal,shared}/` <- `personal/` & `shared/` Hot layers
- `Agent Memory/Inbox/` -> staged into `inbox/YYYY-MM-DD/`, indexed live, moved to `Agent Memory/Inbox/Processed/`, and pushed to Git.

## 3. Gemini Gems & Mobile Capture (iPhone / Android / iPad)

Create two Gems in Gemini (signed in as `robstrange@gmail.com`):
1. **Work Gem:** Attach Drive folder `Agent Memory/Work (Hot Layer)`.
2. **Personal & Shared Gem:** Attach Drive folder `Agent Memory/Personal & Shared (Hot Layer)`.

For mobile captures from **Gemini** or **Grok**, either send via **Hermes** (`log_memory`) or save a Google Doc / `.md` / `.txt` note inside `Agent Memory/Inbox/` (optionally inside `Inbox/work/`, `Inbox/personal/`, or `Inbox/shared/`).
