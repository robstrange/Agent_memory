"""Command-line interface for validating, indexing, searching, and serving memory."""

from __future__ import annotations

import argparse
import datetime as dt
import re
import sys
import uuid
from dataclasses import replace
from pathlib import Path

from .auth import generate_tokens
from .config import ALL_CATEGORIES, CONFIDENCE_LEVELS, MemoryConfig, NAMESPACES, SCOPE_READ_MAP
from .embeddings import create_embedding_provider
from .frontmatter import dump_frontmatter
from .indexer import HybridIndex
from .redact import redact_text, scan_repo
from .schema import validate_repo
from .service import MemoryService

SAFE_CLIENT_RE = re.compile(r"[^a-z0-9-]+")


def _cmd_validate(repo_path: Path) -> int:
    result = validate_repo(repo_path.resolve())
    if result.ok:
        print(f"OK: validated {result.files_checked} memory files with 0 issues.")
        return 0

    for issue in result.issues:
        print(f"ERROR [{issue.path}]: {issue.message}", file=sys.stderr)
    print(
        f"FAILED: {len(result.issues)} issue(s) across {result.files_checked} file(s).",
        file=sys.stderr,
    )
    return 1


def _cmd_scan_secrets(repo_path: Path) -> int:
    findings = scan_repo(repo_path.resolve())
    if not findings:
        print("OK: 0 potential secrets found.")
        return 0

    for item in findings:
        print(
            f"SECRET [{item.path}:{item.finding.line}] {item.finding.rule} ({item.finding.match_preview})",
            file=sys.stderr,
        )
    print(f"FAILED: {len(findings)} potential secret(s) detected.", file=sys.stderr)
    return 1


def _cmd_new_inbox_note(args: argparse.Namespace) -> int:
    repo_root = Path(args.repo).resolve()
    now = dt.datetime.now(dt.timezone.utc)
    date_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H%M%S")
    short_hex = uuid.uuid4().hex[:4]
    client_slug = SAFE_CLIENT_RE.sub("-", args.client.lower()).strip("-") or "cli"

    redacted_body, findings = redact_text(args.body)
    redacted_title, title_findings = redact_text(args.title or "")

    inbox_dir = repo_root / "inbox" / date_str
    inbox_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{time_str}-{client_slug}-{short_hex}.md"
    target_path = inbox_dir / filename

    meta: dict[str, object] = {
        "id": f"inb_{now.strftime('%Y%m%d_%H%M%S')}_{short_hex}",
        "namespace": args.namespace,
        "suggested_category": args.category,
        "source_client": args.client,
        "captured_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "confidence": args.confidence,
        "is_transcript": bool(args.transcript),
    }
    if redacted_title.strip():
        meta["title"] = redacted_title.strip()
    if args.tags:
        meta["tags"] = args.tags

    target_path.write_text(dump_frontmatter(meta, redacted_body), encoding="utf-8")

    total_redactions = len(findings) + len(title_findings)
    rel = target_path.relative_to(repo_root).as_posix()
    print(f"Created {rel} (redactions applied: {total_redactions})")
    return 0


def _cmd_index(repo_path: Path, full: bool) -> int:
    config = MemoryConfig.from_env(repo_dir=repo_path.resolve())
    provider = create_embedding_provider(config)
    index = HybridIndex(config.index_db_path, embedding_provider=provider)
    try:
        stats = index.index_repo(
            config.repo_dir,
            archive_dir=config.archive_dir,
            force=full,
        )
    finally:
        index.close()

    print(
        f"Indexed: {stats.indexed} | Skipped: {stats.skipped} | Deleted: {stats.deleted} | "
        f"Embeddings computed: {stats.embeddings_computed} (reused: {stats.embeddings_reused}) | "
        f"Backend: {stats.vec_backend} | DB: {config.index_db_path}"
    )
    return 0


def _cmd_search(repo_path: Path, query: str, scope: str, limit: int) -> int:
    config = MemoryConfig.from_env(repo_dir=repo_path.resolve())
    provider = create_embedding_provider(config)
    index = HybridIndex(config.index_db_path, embedding_provider=provider)
    try:
        if index.get_status()["total_docs"] == 0:
            index.index_repo(config.repo_dir, archive_dir=config.archive_dir)
        service = MemoryService(config=config, index=index, git_sync=False)
        res = service.search_memory(scope=scope, query=query, limit=limit)
    finally:
        index.close()

    print(f"Found {res['count']} hit(s) in {res['searched_namespaces']}:")
    for idx, hit in enumerate(res["hits"], start=1):
        print(
            f"{idx}. [{hit['namespace']}/{hit['category']}] {hit['title']} "
            f"(score={hit['score']}, path={hit['path']})"
        )
        print(f"   {hit['snippet']}")
    return 0


def _cmd_serve(repo_path: Path, host: str | None, port: int | None) -> int:
    from .mcp_server import run_server

    config = MemoryConfig.from_env(repo_dir=repo_path.resolve())
    if host:
        config = replace(config, mcp_host=host)
    if port is not None:
        config = replace(config, mcp_port=port)
    run_server(config)
    return 0


def _cmd_generate_tokens() -> int:
    for key, val in generate_tokens().items():
        print(f'{key}="{val}"')
    return 0


def _cmd_sync(repo_path: Path, no_push: bool, dry_run: bool) -> int:
    from .sync import sync_repo

    config = MemoryConfig.from_env(repo_dir=repo_path.resolve())
    res = sync_repo(config, push_ahead=not no_push, dry_run=dry_run)
    print(
        f"Sync: pulled={res.pulled} | pushed={res.pushed} | "
        f"indexed={res.indexed} | skipped={res.skipped} | deleted={res.deleted} | "
        f"backend={res.vec_backend}"
    )
    if res.warning:
        print(f"WARNING: {res.warning}", file=sys.stderr)
    return 0


def _cmd_consolidate(
    repo_path: Path,
    dry_run: bool,
    no_git: bool,
    model: str | None,
) -> int:
    from .consolidator import run_consolidation

    config = MemoryConfig.from_env(repo_dir=repo_path.resolve())
    if model:
        config = replace(config, consolidation_model=model)
    res = run_consolidation(config, dry_run=dry_run, git_sync=not no_git)
    print(
        f"Consolidation [{res.status}] run_id={res.run_id} model={res.model} | "
        f"inbox={res.inbox_processed}/{res.inbox_found} (skipped_pending_pr={res.skipped_pending_pr}) | "
        f"lane_a={res.lane_a_actions} (commit={res.lane_a_commit}) | "
        f"lane_b={res.lane_b_actions} (branch={res.lane_b_branch}, pr={res.lane_b_pr_url})"
    )
    if res.error:
        print(f"ERROR: {res.error}", file=sys.stderr)
        return 1
    return 0


def _cmd_archive(
    repo_path: Path,
    days: int | None,
    dry_run: bool,
    no_git: bool,
) -> int:
    from .archiver import archive_old_transcripts

    config = MemoryConfig.from_env(repo_dir=repo_path.resolve())
    res = archive_old_transcripts(
        config,
        retention_days=days,
        dry_run=dry_run,
        git_sync=not no_git,
    )
    print(
        f"Archive (dry_run={res.dry_run}): scanned={res.scanned} | archived={res.archived} | "
        f"skipped_recent={res.skipped_recent} | skipped_already_archived={res.skipped_already_archived} | "
        f"commit={res.commit_sha}"
    )
    return 0


def _cmd_gdrive_auth(repo_path: Path, port: int) -> int:
    from .gdrive_sync import DriveSyncError, authenticate_gdrive

    config = MemoryConfig.from_env(repo_dir=repo_path.resolve())
    try:
        email = authenticate_gdrive(config, port=port)
    except DriveSyncError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(
        f"Authenticated Google Drive as {email}. Saved OAuth token (chmod 600) at: "
        f"{config.resolved_gdrive_token_path}"
    )
    return 0


def _cmd_gdrive_sync(
    repo_path: Path,
    dry_run: bool,
    no_git: bool,
    hot_only: bool,
    inbox_only: bool,
) -> int:
    from .gdrive_sync import DriveSyncError, sync_gdrive

    if hot_only and inbox_only:
        print("ERROR: --hot-only and --inbox-only cannot be combined.", file=sys.stderr)
        return 2

    config = MemoryConfig.from_env(repo_dir=repo_path.resolve())
    try:
        res = sync_gdrive(
            config,
            dry_run=dry_run,
            git_sync=not no_git,
            sync_hot=not inbox_only,
            sweep_inbox=not hot_only,
        )
    except DriveSyncError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(
        f"GDrive [{res.status}] account={res.account} | "
        f"hot(uploaded={res.hot_uploaded}, skipped={res.hot_skipped}, removed={res.hot_removed}) | "
        f"inbox_swept={res.inbox_swept} | commit={res.commit_sha}"
    )
    if res.message:
        print(f"NOTE: {res.message}")
    return 1 if res.status == "error" else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent-memory",
        description="Central Agent Memory validation, indexing, search, and MCP server CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate", help="Validate repository directory layout and YAML frontmatter.")
    p_val.add_argument("repo", nargs="?", default=".", help="Path to memory repository (default: .)")

    p_scan = sub.add_parser("scan-secrets", help="Scan memory files for accidentally logged secrets.")
    p_scan.add_argument("repo", nargs="?", default=".", help="Path to memory repository (default: .)")

    p_note = sub.add_parser("new-inbox-note", help="Write a redacted staging note into inbox/YYYY-MM-DD/.")
    p_note.add_argument("--repo", default=".", help="Path to memory repository (default: .)")
    p_note.add_argument("--namespace", required=True, choices=NAMESPACES)
    p_note.add_argument("--category", required=True, choices=ALL_CATEGORIES)
    p_note.add_argument("--client", required=True, help="Source client identifier (e.g. hermes-iphone, cursor-mac)")
    p_note.add_argument("--title", default="", help="Optional short title")
    p_note.add_argument("--body", required=True, help="Markdown body to log")
    p_note.add_argument("--confidence", default="high", choices=CONFIDENCE_LEVELS)
    p_note.add_argument("--tag", dest="tags", action="append", default=[], help="Tag (repeatable)")
    p_note.add_argument("--transcript", action="store_true", help="Mark entry as a raw transcript")

    p_idx = sub.add_parser("index", help="Build or incrementally update the local hybrid SQLite index.")
    p_idx.add_argument("repo", nargs="?", default=".", help="Path to memory repository (default: .)")
    p_idx.add_argument("--full", action="store_true", help="Force re-index all documents")

    p_search = sub.add_parser("search", help="Run a hybrid search query against the local index.")
    p_search.add_argument("query", help="Search query string")
    p_search.add_argument("--repo", default=".", help="Path to memory repository (default: .)")
    p_search.add_argument("--scope", default="all", choices=tuple(SCOPE_READ_MAP))
    p_search.add_argument("--limit", type=int, default=8)

    p_serve = sub.add_parser("serve", help="Start the local Tailscale Remote MCP HTTP server.")
    p_serve.add_argument("--repo", default=".", help="Path to memory repository (default: .)")
    p_serve.add_argument("--host", default=None, help="Bind host override (default from config: 127.0.0.1)")
    p_serve.add_argument("--port", type=int, default=None, help="Bind port override (default from config: 8765)")

    sub.add_parser("generate-tokens", help="Generate fresh scoped Bearer tokens for .env.")

    p_sync = sub.add_parser("sync", help="Pull merged origin/main changes and incrementally re-index.")
    p_sync.add_argument("repo", nargs="?", default=".", help="Path to memory repository (default: .)")
    p_sync.add_argument("--no-push", action="store_true", help="Do not push ahead local commits")
    p_sync.add_argument("--dry-run", action="store_true", help="Inspect without mutating git or index")

    p_cons = sub.add_parser("consolidate", help="Run Gemini nightly consolidation (Lane A + Lane B PRs).")
    p_cons.add_argument("repo", nargs="?", default=".", help="Path to memory repository (default: .)")
    p_cons.add_argument("--dry-run", action="store_true", help="Plan and classify without writing files or git")
    p_cons.add_argument("--no-git", action="store_true", help="Disable git commits, pushes, and PR creation")
    p_cons.add_argument("--model", default=None, help="Override Gemini consolidation model")

    p_arch = sub.add_parser("archive", help="Move transcripts older than retention window to cold archive.")
    p_arch.add_argument("repo", nargs="?", default=".", help="Path to memory repository (default: .)")
    p_arch.add_argument("--days", type=int, default=None, help="Override retention days (default: 90)")
    p_arch.add_argument("--dry-run", action="store_true", help="Report eligible files without moving them")
    p_arch.add_argument("--no-git", action="store_true", help="Disable git commit and push")

    p_gauth = sub.add_parser("gdrive-auth", help="Authenticate Google Drive OAuth for the configured account.")
    p_gauth.add_argument("repo", nargs="?", default=".", help="Path to memory repository (default: .)")
    p_gauth.add_argument("--port", type=int, default=0, help="Local OAuth callback port (default: ephemeral)")

    p_gsync = sub.add_parser("gdrive-sync", help="Mirror Hot-layer docs to Google Drive and sweep Drive Inbox.")
    p_gsync.add_argument("repo", nargs="?", default=".", help="Path to memory repository (default: .)")
    p_gsync.add_argument("--dry-run", action="store_true", help="Report planned Drive sync/sweep without mutating")
    p_gsync.add_argument("--no-git", action="store_true", help="Disable git commit and push after inbox sweep")
    p_gsync.add_argument("--hot-only", action="store_true", help="Only mirror Hot-layer docs to Drive")
    p_gsync.add_argument("--inbox-only", action="store_true", help="Only sweep Agent Memory/Inbox/ from Drive")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "validate":
        return _cmd_validate(Path(args.repo))
    if args.command == "scan-secrets":
        return _cmd_scan_secrets(Path(args.repo))
    if args.command == "new-inbox-note":
        return _cmd_new_inbox_note(args)
    if args.command == "index":
        return _cmd_index(Path(args.repo), full=bool(args.full))
    if args.command == "search":
        return _cmd_search(Path(args.repo), query=args.query, scope=args.scope, limit=args.limit)
    if args.command == "serve":
        return _cmd_serve(Path(args.repo), host=args.host, port=args.port)
    if args.command == "generate-tokens":
        return _cmd_generate_tokens()
    if args.command == "sync":
        return _cmd_sync(Path(args.repo), no_push=bool(args.no_push), dry_run=bool(args.dry_run))
    if args.command == "consolidate":
        return _cmd_consolidate(
            Path(args.repo),
            dry_run=bool(args.dry_run),
            no_git=bool(args.no_git),
            model=args.model,
        )
    if args.command == "archive":
        return _cmd_archive(
            Path(args.repo),
            days=args.days,
            dry_run=bool(args.dry_run),
            no_git=bool(args.no_git),
        )
    if args.command == "gdrive-auth":
        return _cmd_gdrive_auth(Path(args.repo), port=int(args.port))
    if args.command == "gdrive-sync":
        return _cmd_gdrive_sync(
            Path(args.repo),
            dry_run=bool(args.dry_run),
            no_git=bool(args.no_git),
            hot_only=bool(args.hot_only),
            inbox_only=bool(args.inbox_only),
        )

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
