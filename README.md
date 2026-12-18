# Agent Memory

Centralized, two-tier Markdown memory repository designed to run privately on an always-on **Mac Mini** via **Tailscale (`tailscale serve`)**, backed by this private GitHub repository (`Agent_memory`).

## Repository Layout

- `shared/` — Context, rules, people, and projects shared across both work and personal agents.
- `personal/` — Personal-only memory namespace.
- `work/` — Work-only memory namespace.
- `inbox/` — Append-only staging notes (`inbox/YYYY-MM-DD/*.md`) written live by agents and consolidated nightly at `02:00`.
- `meta/` — JSON Schema definitions and nightly consolidation audit log (`consolidation-runs.jsonl`).
- `server/` — Python tooling (`agent_memory` package) for validation, secret scanning, hybrid indexing, MCP serving, and Mac Mini deployment.

Each namespace (`shared/`, `personal/`, `work/`) is split into:
- **Hot Layer** (`guidance/`, `people/`, `projects/`, `decisions/`): Curated, high-signal knowledge synced to Google Drive (`robstrange@gmail.com`) and loaded at session start.
- **Cold Layer** (`journal/`, `meetings/`, `research/`, `transcripts/`): Episodic history searchable via hybrid search. Raw transcripts remain in Git for 90 days before moving to `/Users/robai/agent-memory-archive`.

## Validation, Indexing & Search CLI

Run Phase 1 checks with Python 3.10+ (zero external dependencies required):

```bash
PYTHONPATH=server/src python3 -m agent_memory.cli validate .
PYTHONPATH=server/src python3 -m agent_memory.cli scan-secrets .
PYTHONPATH=server/src python3 -m unittest discover -s server/tests -v
```

Index and search locally (uses SQLite `FTS5` immediately, and adds `sqlite-vec` + Gemini embeddings when `server/.venv` + `GEMINI_API_KEY` are configured):

```bash
PYTHONPATH=server/src python3 -m agent_memory.cli index .
PYTHONPATH=server/src python3 -m agent_memory.cli search "tailscale" --scope all
PYTHONPATH=server/src python3 -m agent_memory.cli sync .
PYTHONPATH=server/src python3 -m agent_memory.cli consolidate . --dry-run
PYTHONPATH=server/src python3 -m agent_memory.cli archive . --dry-run
PYTHONPATH=server/src python3 -m agent_memory.cli gdrive-sync . --dry-run
python3 scripts/setup_client.py --client all --scope work --verify
```

See [docs/CLIENT_ONBOARDING.md](docs/CLIENT_ONBOARDING.md) for desktop MCP onboarding, Hermes setup, Google Drive OAuth (`gdrive-auth`), and Gemini Gems mobile capture instructions.

## Mac Mini Setup (`tailscale serve` + `launchd`)

On your Mac Mini inside `"/Users/robai/Documents/Agent Memory"` (`setup-mac-mini.sh` installs and bootstraps `com.agentmemory.mcp`, `com.agentmemory.sync` every 10 min, `com.agentmemory.gdrive` every 15 min, `com.agentmemory.consolidate` nightly at `02:00`, and `com.agentmemory.archive` Sundays at `03:00`):

```bash
cd "/Users/robai/Documents/Agent Memory"
git pull origin main
./server/deploy/setup-mac-mini.sh
```

Then add `GEMINI_API_KEY` to `"/Users/robai/Documents/Agent Memory/.env"`, restart the daemon, verify health, and expose privately on your tailnet:

```bash
launchctl kickstart -k "gui/$(id -u)/com.agentmemory.mcp"
curl http://127.0.0.1:8765/health
tailscale serve --bg http://127.0.0.1:8765
```

This exposes three scoped MCP endpoints privately inside your Tailscale network:
- `https://<mac-mini>.<tailnet>.ts.net/mcp/work` (`MCP_TOKEN_WORK`)
- `https://<mac-mini>.<tailnet>.ts.net/mcp/personal` (`MCP_TOKEN_PERSONAL`)
- `https://<mac-mini>.<tailnet>.ts.net/mcp/all` (`MCP_TOKEN_ALL`)
