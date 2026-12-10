"""ASGI integration tests for scoped Remote MCP HTTP endpoints."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from agent_memory.config import ALL_CATEGORIES, MemoryConfig, NAMESPACES
from agent_memory.embeddings import NullEmbeddingProvider
from agent_memory.frontmatter import dump_frontmatter
from agent_memory.indexer import HybridIndex
from agent_memory.service import MemoryService

try:
    from mcp.server.mcpserver import MCPServer  # noqa: F401
    from starlette.testclient import TestClient

    from agent_memory.mcp_server import create_app

    _HAS_SERVER_DEPS = True
except (ImportError, RuntimeError):
    _HAS_SERVER_DEPS = False


def _setup_repo(root: Path) -> None:
    (root / "inbox").mkdir(parents=True, exist_ok=True)
    for ns in NAMESPACES:
        for cat in ALL_CATEGORIES:
            (root / ns / cat).mkdir(parents=True, exist_ok=True)


def _write_guidance(root: Path, rel_path: str, doc_id: str, title: str, body: str) -> None:
    parts = Path(rel_path).parts
    ns, cat = parts[0], parts[1]
    content = dump_frontmatter(
        {
            "id": doc_id,
            "title": title,
            "namespace": ns,
            "tier": "hot",
            "category": cat,
            "status": "active",
            "superseded_by": None,
            "tags": ["test"],
            "created_at": "2026-12-09T01:00:00Z",
            "updated_at": "2026-12-09T02:00:00Z",
            "sources": ["seed"],
            "archive_path": None,
            "summary": f"Summary of {title}",
        },
        body,
    )
    target = root / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")


def _extract_tool_payload(rpc_body: dict[str, Any]) -> dict[str, Any]:
    result = rpc_body["result"]
    if "structuredContent" in result and result["structuredContent"] is not None:
        return result["structuredContent"]
    text = result["content"][0]["text"]
    return json.loads(text)


@unittest.skipUnless(_HAS_SERVER_DEPS, "server optional dependencies not installed")
class McpServerTests(unittest.TestCase):
    def _create_test_env(self, tmp: str):
        base = Path(tmp)
        repo = base / "repo"
        state = base / "state"
        archive = base / "archive"
        _setup_repo(repo)
        archive.mkdir(parents=True, exist_ok=True)

        _write_guidance(
            repo,
            "shared/guidance/agent-protocol.md",
            "mem_shared",
            "Shared Protocol",
            "Shared rule: bootstrap every session.",
        )
        _write_guidance(
            repo,
            "work/guidance/work.md",
            "mem_work",
            "Work Guidance",
            "Work rule: API uses ProblemDetails.",
        )
        _write_guidance(
            repo,
            "personal/guidance/personal.md",
            "mem_personal",
            "Personal Guidance",
            "Personal rule: weekend woodworking notes.",
        )

        config = MemoryConfig(
            repo_dir=repo,
            state_dir=state,
            archive_dir=archive,
            nightly_time="02:00",
            google_account="robstrange@gmail.com",
            mcp_host="127.0.0.1",
            mcp_port=8765,
            mcp_token_work="tok-work-secret",
            mcp_token_personal="tok-personal-secret",
            mcp_token_all="tok-all-secret",
        )
        index = HybridIndex(config.index_db_path, embedding_provider=NullEmbeddingProvider())
        index.index_repo(repo, archive_dir=archive)
        service = MemoryService(config=config, index=index, git_sync=False)
        app = create_app(config, service=service)
        return app, index, config

    @staticmethod
    def _headers(token: str) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }

    def test_health_and_bearer_auth_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app, index, config = self._create_test_env(tmp)
            try:
                with TestClient(app) as client:
                    health = client.get("/health")
                    self.assertEqual(health.status_code, 200)
                    health_json = health.json()
                    self.assertEqual(health_json["status"], "ok")
                    self.assertEqual(health_json["total_docs"], 3)

                    init_payload = {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "initialize",
                        "params": {
                            "protocolVersion": "2025-03-26",
                            "capabilities": {},
                            "clientInfo": {"name": "test", "version": "0.1"},
                        },
                    }

                    for path in ("/mcp/work", "/mcp/work/", "/mcp/personal", "/mcp/all"):
                        no_auth = client.post(path, json=init_payload, follow_redirects=False)
                        self.assertEqual(no_auth.status_code, 401, f"Expected 401 for {path}")

                        bad_scheme = client.post(
                            path,
                            json=init_payload,
                            headers={"Authorization": f"Basic {config.mcp_token_work}"},
                            follow_redirects=False,
                        )
                        self.assertEqual(bad_scheme.status_code, 401)

                    # Cross-scope tokens must be rejected with 401.
                    self.assertEqual(
                        client.post(
                            "/mcp/work",
                            json=init_payload,
                            headers=self._headers(config.mcp_token_personal),
                            follow_redirects=False,
                        ).status_code,
                        401,
                    )
                    self.assertEqual(
                        client.post(
                            "/mcp/personal",
                            json=init_payload,
                            headers=self._headers(config.mcp_token_all),
                            follow_redirects=False,
                        ).status_code,
                        401,
                    )
                    self.assertEqual(
                        client.post(
                            "/mcp/all",
                            json=init_payload,
                            headers=self._headers(config.mcp_token_work),
                            follow_redirects=False,
                        ).status_code,
                        401,
                    )
            finally:
                index.close()

    def test_mcp_jsonrpc_endpoints_and_scope_filtering(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app, index, config = self._create_test_env(tmp)
            try:
                with TestClient(app) as client:
                    init_payload = {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "initialize",
                        "params": {
                            "protocolVersion": "2025-03-26",
                            "capabilities": {},
                            "clientInfo": {"name": "test", "version": "0.1"},
                        },
                    }

                    # Both /mcp/work and /mcp/work/ work without 307 redirect.
                    for endpoint in ("/mcp/work", "/mcp/work/"):
                        resp = client.post(
                            endpoint,
                            json=init_payload,
                            headers=self._headers(config.mcp_token_work),
                            follow_redirects=False,
                        )
                        self.assertEqual(resp.status_code, 200, f"Unexpected status on {endpoint}: {resp.text}")
                        data = resp.json()
                        self.assertIn("result", data)

                    tools_resp = client.post(
                        "/mcp/work",
                        json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
                        headers=self._headers(config.mcp_token_work),
                    )
                    self.assertEqual(tools_resp.status_code, 200)
                    tool_names = {t["name"] for t in tools_resp.json()["result"]["tools"]}
                    self.assertEqual(
                        tool_names,
                        {"get_guidance", "search_memory", "read_memory", "log_memory", "list_recent"},
                    )

                    call_payload = {
                        "jsonrpc": "2.0",
                        "id": 3,
                        "method": "tools/call",
                        "params": {"name": "get_guidance", "arguments": {}},
                    }

                    work_call = client.post(
                        "/mcp/work",
                        json=call_payload,
                        headers=self._headers(config.mcp_token_work),
                    )
                    self.assertEqual(work_call.status_code, 200, work_call.text)
                    work_data = _extract_tool_payload(work_call.json())
                    self.assertEqual(work_data["active_scope"], "work+shared")
                    work_paths = [g["path"] for g in work_data["core_guidance"]]
                    self.assertIn("shared/guidance/agent-protocol.md", work_paths)
                    self.assertIn("work/guidance/work.md", work_paths)
                    self.assertNotIn("personal/guidance/personal.md", work_paths)

                    personal_call = client.post(
                        "/mcp/personal",
                        json=call_payload,
                        headers=self._headers(config.mcp_token_personal),
                    )
                    self.assertEqual(personal_call.status_code, 200, personal_call.text)
                    personal_data = _extract_tool_payload(personal_call.json())
                    self.assertEqual(personal_data["active_scope"], "personal+shared")
                    personal_paths = [g["path"] for g in personal_data["core_guidance"]]
                    self.assertIn("shared/guidance/agent-protocol.md", personal_paths)
                    self.assertIn("personal/guidance/personal.md", personal_paths)
                    self.assertNotIn("work/guidance/work.md", personal_paths)

                    all_call = client.post(
                        "/mcp/all",
                        json=call_payload,
                        headers=self._headers(config.mcp_token_all),
                    )
                    self.assertEqual(all_call.status_code, 200, all_call.text)
                    all_data = _extract_tool_payload(all_call.json())
                    self.assertEqual(all_data["active_scope"], "work+personal+shared")
                    all_paths = [g["path"] for g in all_data["core_guidance"]]
                    self.assertIn("shared/guidance/agent-protocol.md", all_paths)
                    self.assertIn("work/guidance/work.md", all_paths)
                    self.assertIn("personal/guidance/personal.md", all_paths)
            finally:
                index.close()


if __name__ == "__main__":
    unittest.main()
