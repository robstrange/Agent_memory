#!/usr/bin/env python3
"""Multi-device client onboarding helper for Central Agent Memory."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "server" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from agent_memory.config import MemoryConfig, SCOPE_READ_MAP  # noqa: E402

CLIENT_CHOICES = (
    "antigravity",
    "claude-code",
    "cursor",
    "codex",
    "hermes",
    "gemini-gems",
    "all",
)


def mask_secret(token: str) -> str:
    """Return a non-sensitive masked preview of a Bearer token."""
    cleaned = token.strip()
    if not cleaned:
        return "<unset>"
    if len(cleaned) <= 10:
        return "***"
    return f"{cleaned[:4]}...{cleaned[-4:]}"


def detect_tailscale_serve_url(port: int = 8765) -> str | None:
    """Inspect `tailscale serve status` for an HTTPS proxy pointing to 127.0.0.1:<port>."""
    try:
        proc = subprocess.run(
            ["tailscale", "serve", "status"],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None

    current_url: str | None = None
    port_markers = (f"127.0.0.1:{port}", f"localhost:{port}")
    for line in proc.stdout.splitlines():
        stripped = line.strip()
        if stripped.startswith("https://"):
            current_url = stripped.split()[0].rstrip("/")
        elif current_url and any(marker in stripped for marker in port_markers):
            return current_url
    return None


def resolve_base_url(config: MemoryConfig, *, base_url: str | None, local: bool) -> str:
    """Resolve base URL from CLI flags or Tailscale Serve status."""
    if base_url:
        return base_url.rstrip("/")
    if local:
        return f"http://{config.mcp_host}:{config.mcp_port}"
    ts_url = detect_tailscale_serve_url(config.mcp_port)
    if ts_url:
        return ts_url
    return f"http://{config.mcp_host}:{config.mcp_port}"


def token_env_var_for_scope(scope: str) -> str:
    return f"MCP_TOKEN_{scope.upper()}"


def resolve_scope_token(config: MemoryConfig, scope: str, explicit_token: str | None) -> str:
    if explicit_token and explicit_token.strip():
        return explicit_token.strip()
    mapping = {
        "work": config.mcp_token_work,
        "personal": config.mcp_token_personal,
        "all": config.mcp_token_all,
    }
    return mapping.get(scope, "").strip()


def build_mcp_entry(url: str, token: str, *, include_type: bool = False) -> dict[str, Any]:
    """Build a Streamable HTTP MCP server entry with Bearer authentication."""
    entry: dict[str, Any] = {}
    if include_type:
        entry["type"] = "http"
    entry["url"] = url
    entry["headers"] = {"Authorization": f"Bearer {token}"}
    return entry


def merge_json_mcp_config(
    existing_text: str | None,
    server_name: str,
    entry: dict[str, Any],
) -> str:
    """Merge an MCP server entry into a JSON config file containing `mcpServers`."""
    data: dict[str, Any] = {}
    if existing_text and existing_text.strip():
        parsed = json.loads(existing_text)
        if not isinstance(parsed, dict):
            raise ValueError("Existing JSON config root must be an object.")
        data = parsed

    servers = data.get("mcpServers")
    if servers is None:
        servers = {}
        data["mcpServers"] = servers
    if not isinstance(servers, dict):
        raise ValueError("Existing JSON config 'mcpServers' must be an object.")

    servers[server_name] = entry
    return json.dumps(data, indent=2) + "\n"


def _merge_hermes_yaml_stdlib(
    existing_text: str | None,
    server_name: str,
    url: str,
    token: str,
) -> str:
    """Stdlib fallback to add/replace a server under top-level `mcp_servers:` in YAML."""
    block = [
        f"  {server_name}:",
        f"    url: {json.dumps(url)}",
        "    headers:",
        f"      Authorization: {json.dumps(f'Bearer {token}')}",
    ]
    if not existing_text or not existing_text.strip():
        return "\n".join(["mcp_servers:", *block]) + "\n"

    lines = existing_text.splitlines()
    out: list[str] = []
    in_mcp = False
    replaced = False
    skipping_existing = False

    for line in lines:
        is_top_level = bool(line) and not line[0].isspace() and not line.lstrip().startswith("#")
        if is_top_level:
            if in_mcp and not replaced:
                out.extend(block)
                replaced = True
            in_mcp = line.strip() == "mcp_servers:" or line.strip().startswith("mcp_servers:")
            skipping_existing = False
            if in_mcp and line.strip() in ("mcp_servers: {}", "mcp_servers: null"):
                out.append("mcp_servers:")
                continue
            out.append(line)
            continue

        if in_mcp:
            if re.match(rf"^  {re.escape(server_name)}\s*:", line):
                out.extend(block)
                replaced = True
                skipping_existing = True
                continue
            if skipping_existing:
                if line.startswith("    ") or not line.strip():
                    continue
                skipping_existing = False
        out.append(line)

    if in_mcp and not replaced:
        out.extend(block)
    elif not in_mcp and not replaced:
        if out and out[-1].strip():
            out.append("")
        out.append("mcp_servers:")
        out.extend(block)

    return "\n".join(out) + "\n"


def merge_hermes_yaml_config(
    existing_text: str | None,
    server_name: str,
    url: str,
    token: str,
) -> str:
    """Merge an MCP server entry into `~/.hermes/config.yaml` under `mcp_servers`."""
    try:
        import yaml  # type: ignore

        data: dict[str, Any] = {}
        if existing_text and existing_text.strip():
            parsed = yaml.safe_load(existing_text)
            if isinstance(parsed, dict):
                data = parsed
        mcp_servers = data.get("mcp_servers")
        if not isinstance(mcp_servers, dict):
            mcp_servers = {}
            data["mcp_servers"] = mcp_servers
        mcp_servers[server_name] = {
            "url": url,
            "headers": {"Authorization": f"Bearer {token}"},
        }
        return yaml.safe_dump(data, sort_keys=False, default_flow_style=False)
    except ImportError:
        return _merge_hermes_yaml_stdlib(existing_text, server_name, url, token)


def build_claude_code_command(
    server_name: str,
    url: str,
    token: str,
    *,
    scope: str = "user",
) -> list[str]:
    """Return the `claude mcp add` command for Streamable HTTP with Bearer auth."""
    return [
        "claude",
        "mcp",
        "add",
        "--transport",
        "http",
        "--scope",
        scope,
        server_name,
        url,
        "--header",
        f"Authorization: Bearer {token}",
    ]


def build_codex_command(
    server_name: str,
    url: str,
    env_var_name: str,
) -> list[str]:
    """Return the `codex mcp add` command referencing a Bearer token env variable."""
    return [
        "codex",
        "mcp",
        "add",
        server_name,
        "--url",
        url,
        "--bearer-token-env-var",
        env_var_name,
    ]


def render_gemini_gems_guide(google_account: str, root_folder: str) -> str:
    """Return ready-to-paste setup instructions for Gemini Gems & mobile capture."""
    return f"""=== Gemini Gems & Mobile Capture ({google_account}) ===

1. Work Gem (Google Gemini App / Web):
   - Knowledge Folder: Google Drive -> `{root_folder}/Work (Hot Layer)`
   - Instructions:
     "You have read access to my Work Hot-Layer memory folder (`guidance/`, `people/`, `projects/`, `decisions/`). Always respect these rules and project states. When I say 'save to memory', format a concise Markdown note with `namespace: work` and `category: <category>` so I can drop it in `{root_folder}/Inbox/` or send it via Hermes."

2. Personal & Shared Gem (Google Gemini App / Web):
   - Knowledge Folder: Google Drive -> `{root_folder}/Personal & Shared (Hot Layer)`
   - Instructions:
     "You have read access to my Personal and Shared Hot-Layer memory folders. Use `shared/guidance/` and `personal/guidance/` as ground truth. Never mix work-only facts unless I ask. When I want to log a new memory, draft a concise Markdown note for `{root_folder}/Inbox/`."

3. Mobile Capture (iPhone / Android / iPad — Gemini or Grok):
   - Preferred: Send directly to Hermes (connected over Tailscale/local MCP `log_memory`).
   - Drive Inbox fallback: Save a Google Doc, `.md`, or `.txt` file inside `{root_folder}/Inbox/` (or `Inbox/work/`, `Inbox/personal/`, `Inbox/shared/`). Optional top lines:
     `namespace: work`
     `category: decisions`
     `tags: mobile, architecture`
"""


def verify_mcp_endpoint(url: str, token: str, timeout: float = 10.0) -> tuple[bool, str]:
    """Send an authenticated `tools/list` JSON-RPC request to verify connectivity."""
    if not token:
        return False, "Missing Bearer token for selected scope."
    payload = json.dumps(
        {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        method="POST",
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            tools = sorted(t["name"] for t in body.get("result", {}).get("tools", []))
            return True, f"HTTP {resp.status} OK ({len(tools)} tools: {', '.join(tools)})"
    except urllib.error.HTTPError as exc:
        return False, f"HTTP {exc.code}: {exc.reason}"
    except Exception as exc:
        return False, str(exc)


def _write_with_backup(path: Path, content: str) -> Path | None:
    path.parent.mkdir(parents=True, exist_ok=True)
    backup_path: Path | None = None
    if path.is_file():
        stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        backup_path = path.with_name(f"{path.name}.bak.{stamp}")
        shutil.copy2(path, backup_path)
        os.chmod(backup_path, 0o600)
    path.write_text(content, encoding="utf-8")
    os.chmod(path, 0o600)
    return backup_path


def _mask_cmd(cmd: list[str], secret: str) -> list[str]:
    if not secret:
        return cmd
    masked = mask_secret(secret)
    return [part.replace(secret, masked) for part in cmd]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="setup_client.py",
        description="Onboard desktop MCP clients, Hermes, and Gemini Gems to Central Agent Memory.",
    )
    parser.add_argument("--client", required=True, choices=CLIENT_CHOICES)
    parser.add_argument(
        "--scope",
        default=None,
        choices=tuple(SCOPE_READ_MAP),
        help="Endpoint scope (default: 'all' for hermes, 'work' otherwise)",
    )
    parser.add_argument("--repo", default=str(REPO_ROOT), help="Path to Agent Memory repo")
    parser.add_argument("--base-url", default=None, help="Override MCP server base URL")
    parser.add_argument("--local", action="store_true", help="Use http://127.0.0.1:8765 instead of Tailscale URL")
    parser.add_argument("--token", default=None, help="Explicit Bearer token override")
    parser.add_argument("--server-name", default=None, help="MCP server name (default: agent-memory-<scope>)")
    parser.add_argument("--home", default=None, help="Override home directory (for testing)")
    parser.add_argument("--apply", action="store_true", help="Write local config files or run CLI add commands")
    parser.add_argument("--dry-run", action="store_true", help="Preview changes without modifying files (default)")
    parser.add_argument("--verify", action="store_true", help="Test live authenticated MCP tools/list")
    parser.add_argument("--show-tokens", action="store_true", help="Print unmasked Bearer tokens in previews")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    config = MemoryConfig.from_env(repo_dir=Path(args.repo).resolve())
    scope = args.scope or ("all" if args.client == "hermes" else "work")
    server_name = args.server_name or f"agent-memory-{scope}"
    base_url = resolve_base_url(config, base_url=args.base_url, local=bool(args.local))
    endpoint_url = f"{base_url}/mcp/{scope}"
    token = resolve_scope_token(config, scope, args.token)
    display_token = token if args.show_tokens else mask_secret(token)
    home_dir = Path(args.home).expanduser().resolve() if args.home else Path.home()
    do_apply = bool(args.apply) and not bool(args.dry_run)

    clients = (
        ("antigravity", "claude-code", "cursor", "codex", "hermes", "gemini-gems")
        if args.client == "all"
        else (args.client,)
    )

    print(f"Endpoint: {endpoint_url} (scope={scope}, token={mask_secret(token)}, apply={do_apply})")

    for client in clients:
        if client == "antigravity":
            cfg_path = home_dir / ".gemini" / "config" / "mcp_config.json"
            existing = cfg_path.read_text(encoding="utf-8") if cfg_path.is_file() else None
            preview = merge_json_mcp_config(
                existing, server_name, build_mcp_entry(endpoint_url, display_token)
            )
            if do_apply:
                actual = merge_json_mcp_config(
                    existing, server_name, build_mcp_entry(endpoint_url, token)
                )
                bak = _write_with_backup(cfg_path, actual)
                print(f"[antigravity] Updated {cfg_path}" + (f" (backup: {bak})" if bak else ""))
            else:
                print(f"\n[antigravity] Would update {cfg_path}:\n{preview.rstrip()}")

        elif client == "cursor":
            cfg_path = home_dir / ".cursor" / "mcp.json"
            existing = cfg_path.read_text(encoding="utf-8") if cfg_path.is_file() else None
            preview = merge_json_mcp_config(
                existing,
                server_name,
                build_mcp_entry(endpoint_url, display_token, include_type=True),
            )
            if do_apply:
                actual = merge_json_mcp_config(
                    existing,
                    server_name,
                    build_mcp_entry(endpoint_url, token, include_type=True),
                )
                bak = _write_with_backup(cfg_path, actual)
                print(f"[cursor] Updated {cfg_path}" + (f" (backup: {bak})" if bak else ""))
            else:
                print(f"\n[cursor] Would update {cfg_path}:\n{preview.rstrip()}")

        elif client == "hermes":
            cfg_path = home_dir / ".hermes" / "config.yaml"
            hermes_url = endpoint_url if args.base_url else f"http://{config.mcp_host}:{config.mcp_port}/mcp/{scope}"
            existing = cfg_path.read_text(encoding="utf-8") if cfg_path.is_file() else None
            preview = merge_hermes_yaml_config(existing, server_name, hermes_url, display_token)
            if do_apply:
                actual = merge_hermes_yaml_config(existing, server_name, hermes_url, token)
                bak = _write_with_backup(cfg_path, actual)
                print(f"[hermes] Updated {cfg_path}" + (f" (backup: {bak})" if bak else ""))
            else:
                print(f"\n[hermes] Would update {cfg_path}:\n{preview.rstrip()}")

        elif client == "claude-code":
            cmd = build_claude_code_command(server_name, endpoint_url, token)
            shown = cmd if args.show_tokens else _mask_cmd(cmd, token)
            if do_apply:
                subprocess.run(cmd, check=True)
                print(f"[claude-code] Registered '{server_name}' via claude mcp add.")
            else:
                print(f"\n[claude-code] Command:\n  {' '.join(shown)}")

        elif client == "codex":
            env_var = token_env_var_for_scope(scope)
            cmd = build_codex_command(server_name, endpoint_url, env_var)
            if do_apply:
                subprocess.run(cmd, check=True)
                print(f"[codex] Registered '{server_name}' via codex mcp add (set {env_var} in shell).")
            else:
                print(
                    f"\n[codex] Command (export {env_var}={display_token} first):\n  {' '.join(cmd)}"
                )

        elif client == "gemini-gems":
            print("\n" + render_gemini_gems_guide(config.google_account, config.gdrive_root_folder))

    if args.verify:
        ok, detail = verify_mcp_endpoint(endpoint_url, token)
        print(f"\n[verify] {endpoint_url}: {'PASS' if ok else 'FAIL'} — {detail}")
        return 0 if ok else 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
