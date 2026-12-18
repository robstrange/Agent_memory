"""Unit tests for scripts/setup_client.py onboarding helper."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SETUP_SCRIPT = REPO_ROOT / "scripts" / "setup_client.py"

_SPEC = importlib.util.spec_from_file_location("setup_client", SETUP_SCRIPT)
assert _SPEC and _SPEC.loader
setup_client = importlib.util.module_from_spec(_SPEC)
sys.modules["setup_client"] = setup_client
_SPEC.loader.exec_module(setup_client)


class SetupClientTests(unittest.TestCase):
    def test_json_and_yaml_mergers_preserve_existing_entries(self) -> None:
        existing_json = json.dumps(
            {
                "mcpServers": {
                    "existing-tool": {"command": "echo", "args": ["ok"]},
                }
            }
        )
        merged_json = setup_client.merge_json_mcp_config(
            existing_json,
            "agent-memory-work",
            setup_client.build_mcp_entry("https://mini.ts.net/mcp/work", "tok123"),
        )
        parsed = json.loads(merged_json)
        self.assertIn("existing-tool", parsed["mcpServers"])
        self.assertEqual(parsed["mcpServers"]["agent-memory-work"]["url"], "https://mini.ts.net/mcp/work")
        self.assertEqual(
            parsed["mcpServers"]["agent-memory-work"]["headers"]["Authorization"],
            "Bearer tok123",
        )

        existing_yaml = (
            "model: gpt-5\n"
            "mcp_servers:\n"
            "  gog:\n"
            "    command: npx\n"
            "    args:\n"
            "      - gog\n"
        )
        merged_yaml = setup_client.merge_hermes_yaml_config(
            existing_yaml,
            "agent-memory-all",
            "http://127.0.0.1:8765/mcp/all",
            "tok_all_secret",
        )
        self.assertIn("gog:", merged_yaml)
        self.assertIn("agent-memory-all:", merged_yaml)
        self.assertIn("http://127.0.0.1:8765/mcp/all", merged_yaml)
        self.assertIn("Bearer tok_all_secret", merged_yaml)

        # Stdlib fallback also works directly
        merged_stdlib = setup_client._merge_hermes_yaml_stdlib(
            existing_yaml,
            "agent-memory-all",
            "http://127.0.0.1:8765/mcp/all",
            "tok_all_secret",
        )
        self.assertIn("gog:", merged_stdlib)
        self.assertIn("agent-memory-all:", merged_stdlib)
        self.assertIn("Bearer tok_all_secret", merged_stdlib)

    def test_command_builders_and_gemini_guide(self) -> None:
        claude_cmd = setup_client.build_claude_code_command(
            "agent-memory-work",
            "https://mini.ts.net/mcp/work",
            "tok_work",
        )
        self.assertEqual(
            claude_cmd,
            [
                "claude",
                "mcp",
                "add",
                "--transport",
                "http",
                "--scope",
                "user",
                "agent-memory-work",
                "https://mini.ts.net/mcp/work",
                "--header",
                "Authorization: Bearer tok_work",
            ],
        )

        codex_cmd = setup_client.build_codex_command(
            "agent-memory-work",
            "https://mini.ts.net/mcp/work",
            "MCP_TOKEN_WORK",
        )
        self.assertEqual(
            codex_cmd,
            [
                "codex",
                "mcp",
                "add",
                "agent-memory-work",
                "--url",
                "https://mini.ts.net/mcp/work",
                "--bearer-token-env-var",
                "MCP_TOKEN_WORK",
            ],
        )

        guide = setup_client.render_gemini_gems_guide("robstrange@gmail.com", "Agent Memory")
        self.assertIn("Agent Memory/Work (Hot Layer)", guide)
        self.assertIn("Agent Memory/Personal & Shared (Hot Layer)", guide)
        self.assertIn("Agent Memory/Inbox/", guide)

    def test_cli_dry_run_and_apply_with_temp_home(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            home = base / "home"
            repo = base / "repo"
            repo.mkdir(parents=True, exist_ok=True)
            (repo / ".env").write_text(
                'MCP_TOKEN_WORK="secret_work_token_123456"\n'
                'MCP_TOKEN_ALL="secret_all_token_654321"\n',
                encoding="utf-8",
            )

            # Dry-run writes zero files
            rc_dry = setup_client.main(
                [
                    "--client",
                    "all",
                    "--scope",
                    "work",
                    "--repo",
                    str(repo),
                    "--base-url",
                    "https://mini.ts.net",
                    "--home",
                    str(home),
                    "--dry-run",
                ]
            )
            self.assertEqual(rc_dry, 0)
            self.assertFalse((home / ".gemini/config/mcp_config.json").exists())
            self.assertFalse((home / ".cursor/mcp.json").exists())
            self.assertFalse((home / ".hermes/config.yaml").exists())

            # Apply writes antigravity, cursor, and hermes configs safely
            for client, scope in (("antigravity", "work"), ("cursor", "work"), ("hermes", "all")):
                rc = setup_client.main(
                    [
                        "--client",
                        client,
                        "--scope",
                        scope,
                        "--repo",
                        str(repo),
                        "--base-url",
                        "https://mini.ts.net",
                        "--home",
                        str(home),
                        "--apply",
                    ]
                )
                self.assertEqual(rc, 0)

            agy_cfg = json.loads((home / ".gemini/config/mcp_config.json").read_text(encoding="utf-8"))
            self.assertEqual(
                agy_cfg["mcpServers"]["agent-memory-work"]["url"],
                "https://mini.ts.net/mcp/work",
            )
            cursor_cfg = json.loads((home / ".cursor/mcp.json").read_text(encoding="utf-8"))
            self.assertEqual(cursor_cfg["mcpServers"]["agent-memory-work"]["type"], "http")
            hermes_text = (home / ".hermes/config.yaml").read_text(encoding="utf-8")
            self.assertIn("agent-memory-all", hermes_text)


if __name__ == "__main__":
    unittest.main()
