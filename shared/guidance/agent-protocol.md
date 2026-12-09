---
id: "mem_shared_agent_protocol"
title: "Universal Agent Memory Protocol"
namespace: "shared"
tier: "hot"
category: "guidance"
status: "active"
superseded_by: null
tags: ["protocol", "mcp", "workflow"]
created_at: "2026-12-09T00:00:00Z"
updated_at: "2026-12-09T00:00:00Z"
sources:
  - "seed:phase1"
archive_path: null
summary: "Standard operating rules for reading guidance, searching episodic memory, and logging updates to inbox."
---

# Universal Agent Memory Protocol

Every connected AI agent and assistant should follow these four rules:

1. **Bootstrap at Session Start:**
   - Call `get_guidance` once at the beginning of a session to load active preferences, standards, and project context for your current scope.
2. **Search Before Asking:**
   - Call `search_memory` (and `read_memory` when details matter) before asking the user to repeat decisions, people context, or project history.
3. **Log Durable Learnings to `inbox/`:**
   - Whenever a meaningful decision, preference, person update, project milestone, or research takeaway emerges—or at end-of-day wrap-up—call `log_memory`.
   - Always choose the narrowest accurate namespace (`work`, `personal`, or `shared`). When ambiguous, confirm with the user before logging.
4. **Protect Boundaries & Secrets:**
   - Never copy secrets, API keys, passwords, tokens, or raw credentials into memory entries.
   - Respect the endpoint scope (`work+shared` vs. `personal+shared` vs. `all`) and never attempt to bridge private personal and work information unless explicitly instructed.
