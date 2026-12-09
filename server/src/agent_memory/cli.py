"""Command-line interface for validating, scanning, and staging memory entries."""

from __future__ import annotations

import argparse
import datetime as dt
import re
import sys
import uuid
from pathlib import Path

from .config import ALL_CATEGORIES, CONFIDENCE_LEVELS, NAMESPACES
from .frontmatter import dump_frontmatter
from .redact import redact_text, scan_repo
from .schema import validate_repo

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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent-memory",
        description="Central Agent Memory validation, secret scanning, and inbox CLI.",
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

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
