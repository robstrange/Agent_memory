# Agent Memory

Centralized, two-tier Markdown memory repository designed to run privately on an always-on **Mac Mini** via **Tailscale (`tailscale serve`)**, backed by this private GitHub repository (`Agent_memory`).

## Repository Layout

- `shared/` — Context, rules, people, and projects shared across both work and personal agents.
- `personal/` — Personal-only memory namespace.
- `work/` — Work-only memory namespace.
- `inbox/` — Append-only staging notes (`inbox/YYYY-MM-DD/*.md`) written live by agents and consolidated nightly at `02:00`.
- `meta/` — JSON Schema definitions and nightly consolidation audit log (`consolidation-runs.jsonl`).
- `server/` — Python tooling (`agent_memory` package) for validation, secret scanning, indexing, MCP serving, and nightly consolidation.

Each namespace (`shared/`, `personal/`, `work/`) is split into:
- **Hot Layer** (`guidance/`, `people/`, `projects/`, `decisions/`): Curated, high-signal knowledge synced to Google Drive (`robstrange@gmail.com`) and loaded at session start.
- **Cold Layer** (`journal/`, `meetings/`, `research/`, `transcripts/`): Episodic history searchable via hybrid search. Raw transcripts remain in Git for 90 days before moving to `/Users/robai/agent-memory-archive`.

## Phase 1 Validation & Secret Scanning

Run all checks locally with Python 3.10+ (zero external dependencies required for Phase 1):

```bash
PYTHONPATH=server/src python3 -m agent_memory.cli validate .
PYTHONPATH=server/src python3 -m agent_memory.cli scan-secrets .
PYTHONPATH=server/src python3 -m unittest discover -s server/tests -v
```

Create a test staging note in `inbox/`:

```bash
PYTHONPATH=server/src python3 -m agent_memory.cli new-inbox-note \
  --repo . \
  --namespace shared \
  --category journal \
  --client cli-test \
  --title "Initial memory test" \
  --body "Verified local inbox capture and secret redaction."
```

## Syncing to GitHub (`Agent_memory`) and the Mac Mini

1. Push this directory to your private `Agent_memory` GitHub repo:
   ```bash
   git add .
   git commit -m "Phase 1: scaffold central agent memory repo and validator"
   gh repo create Agent_memory --private --source=. --remote=origin --push
   # Or, if the remote repo already exists:
   # git remote add origin https://github.com/<your-github-user>/Agent_memory.git
   # git push -u origin main
   ```
2. On the Mac Mini, clone or pull into `/Users/robai/Documents/Agent Memory` (always quote paths with spaces):
   ```bash
   gh repo clone Agent_memory "/Users/robai/Documents/Agent Memory"
   ```
