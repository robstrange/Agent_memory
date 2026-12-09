"""Frontmatter and repository structure validation for Central Agent Memory."""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass, field
from pathlib import Path

from .config import (
    ALL_CATEGORIES,
    CONFIDENCE_LEVELS,
    HOT_CATEGORIES,
    NAMESPACES,
    STATUSES,
)
from .frontmatter import FrontmatterError, parse_frontmatter

DATE_DIR_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

CANONICAL_REQUIRED_KEYS: tuple[str, ...] = (
    "id",
    "title",
    "namespace",
    "tier",
    "category",
    "status",
    "tags",
    "created_at",
    "updated_at",
    "sources",
    "summary",
)

INBOX_REQUIRED_KEYS: tuple[str, ...] = (
    "id",
    "namespace",
    "suggested_category",
    "source_client",
    "captured_at",
    "confidence",
    "is_transcript",
)


@dataclass(frozen=True)
class ValidationIssue:
    """Single schema or structure validation failure."""

    path: str
    message: str


@dataclass
class ValidationResult:
    """Aggregated validation report across the memory repository."""

    files_checked: int = 0
    issues: list[ValidationIssue] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return len(self.issues) == 0


def _is_valid_iso_timestamp(value: object) -> bool:
    """Return True if value is a valid ISO-8601 date-time string with time component."""
    if not isinstance(value, str) or "T" not in value:
        return False
    candidate = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        dt.datetime.fromisoformat(candidate)
        return True
    except ValueError:
        return False


def _is_nonempty_str(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_str_list(value: object) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def validate_canonical_file(path: Path, repo_root: Path) -> tuple[str | None, list[ValidationIssue]]:
    """Validate a single canonical Markdown file under {namespace}/{category}/."""
    rel = path.relative_to(repo_root).as_posix()
    issues: list[ValidationIssue] = []

    parts = path.relative_to(repo_root).parts
    if len(parts) < 3:
        issues.append(
            ValidationIssue(rel, "Canonical memory file must live under <namespace>/<category>/...")
        )
        return None, issues

    path_namespace, path_category = parts[0], parts[1]
    if path_namespace not in NAMESPACES:
        issues.append(ValidationIssue(rel, f"Invalid namespace folder {path_namespace!r}."))
    if path_category not in ALL_CATEGORIES:
        issues.append(ValidationIssue(rel, f"Invalid category folder {path_category!r}."))

    try:
        text = path.read_text(encoding="utf-8")
        meta, body = parse_frontmatter(text)
    except (OSError, FrontmatterError) as exc:
        issues.append(ValidationIssue(rel, str(exc)))
        return None, issues

    for key in CANONICAL_REQUIRED_KEYS:
        if key not in meta:
            issues.append(ValidationIssue(rel, f"Missing required frontmatter key {key!r}."))

    doc_id = meta.get("id")
    if "id" in meta and not _is_nonempty_str(doc_id):
        issues.append(ValidationIssue(rel, "'id' must be a non-empty string."))

    if "title" in meta and not _is_nonempty_str(meta.get("title")):
        issues.append(ValidationIssue(rel, "'title' must be a non-empty string."))

    if "summary" in meta and not _is_nonempty_str(meta.get("summary")):
        issues.append(ValidationIssue(rel, "'summary' must be a non-empty string."))

    ns = meta.get("namespace")
    if "namespace" in meta:
        if ns not in NAMESPACES:
            issues.append(ValidationIssue(rel, f"'namespace' must be one of {NAMESPACES}, got {ns!r}."))
        elif ns != path_namespace:
            issues.append(
                ValidationIssue(rel, f"'namespace' ({ns!r}) does not match folder ({path_namespace!r}).")
            )

    cat = meta.get("category")
    if "category" in meta:
        if cat not in ALL_CATEGORIES:
            issues.append(
                ValidationIssue(rel, f"'category' must be one of {ALL_CATEGORIES}, got {cat!r}.")
            )
        elif cat != path_category:
            issues.append(
                ValidationIssue(rel, f"'category' ({cat!r}) does not match folder ({path_category!r}).")
            )

    expected_tier = "hot" if path_category in HOT_CATEGORIES else "cold"
    tier = meta.get("tier")
    if "tier" in meta and tier != expected_tier:
        issues.append(
            ValidationIssue(
                rel,
                f"'tier' must be {expected_tier!r} for category {path_category!r}, got {tier!r}.",
            )
        )

    status = meta.get("status")
    if "status" in meta:
        if status not in STATUSES:
            issues.append(ValidationIssue(rel, f"'status' must be one of {STATUSES}, got {status!r}."))
        elif status == "superseded" and not _is_nonempty_str(meta.get("superseded_by")):
            issues.append(
                ValidationIssue(rel, "'superseded_by' is required when status is 'superseded'.")
            )
        elif status == "archived" and not _is_nonempty_str(meta.get("archive_path")):
            issues.append(
                ValidationIssue(rel, "'archive_path' is required when status is 'archived'.")
            )

    for list_key in ("tags", "sources"):
        if list_key in meta and not _is_str_list(meta.get(list_key)):
            issues.append(ValidationIssue(rel, f"'{list_key}' must be a list of strings."))

    for ts_key in ("created_at", "updated_at"):
        if ts_key in meta and not _is_valid_iso_timestamp(meta.get(ts_key)):
            issues.append(
                ValidationIssue(rel, f"'{ts_key}' must be an ISO-8601 timestamp (e.g. 2026-12-09T02:00:00Z).")
            )

    if not body.strip():
        issues.append(ValidationIssue(rel, "Markdown body must not be empty."))

    return (doc_id if isinstance(doc_id, str) else None), issues


def validate_inbox_file(path: Path, repo_root: Path) -> tuple[str | None, list[ValidationIssue]]:
    """Validate a staging inbox entry under inbox/YYYY-MM-DD/*.md."""
    rel = path.relative_to(repo_root).as_posix()
    issues: list[ValidationIssue] = []

    parts = path.relative_to(repo_root).parts
    if len(parts) != 3 or parts[0] != "inbox" or not DATE_DIR_RE.match(parts[1]):
        issues.append(
            ValidationIssue(rel, "Inbox entries must live under inbox/YYYY-MM-DD/<filename>.md.")
        )
    else:
        try:
            dt.date.fromisoformat(parts[1])
        except ValueError:
            issues.append(ValidationIssue(rel, f"Invalid inbox date directory {parts[1]!r}."))

    try:
        text = path.read_text(encoding="utf-8")
        meta, body = parse_frontmatter(text)
    except (OSError, FrontmatterError) as exc:
        issues.append(ValidationIssue(rel, str(exc)))
        return None, issues

    for key in INBOX_REQUIRED_KEYS:
        if key not in meta:
            issues.append(ValidationIssue(rel, f"Missing required inbox key {key!r}."))

    entry_id = meta.get("id")
    if "id" in meta and not _is_nonempty_str(entry_id):
        issues.append(ValidationIssue(rel, "'id' must be a non-empty string."))

    ns = meta.get("namespace")
    if "namespace" in meta and ns not in NAMESPACES:
        issues.append(ValidationIssue(rel, f"'namespace' must be one of {NAMESPACES}, got {ns!r}."))

    cat = meta.get("suggested_category")
    if "suggested_category" in meta and cat not in ALL_CATEGORIES:
        issues.append(
            ValidationIssue(rel, f"'suggested_category' must be one of {ALL_CATEGORIES}, got {cat!r}.")
        )

    if "source_client" in meta and not _is_nonempty_str(meta.get("source_client")):
        issues.append(ValidationIssue(rel, "'source_client' must be a non-empty string."))

    if "captured_at" in meta and not _is_valid_iso_timestamp(meta.get("captured_at")):
        issues.append(ValidationIssue(rel, "'captured_at' must be an ISO-8601 timestamp."))

    conf = meta.get("confidence")
    if "confidence" in meta and conf not in CONFIDENCE_LEVELS:
        issues.append(
            ValidationIssue(rel, f"'confidence' must be one of {CONFIDENCE_LEVELS}, got {conf!r}.")
        )

    if "is_transcript" in meta and not isinstance(meta.get("is_transcript"), bool):
        issues.append(ValidationIssue(rel, "'is_transcript' must be a boolean."))

    if "tags" in meta and not _is_str_list(meta.get("tags")):
        issues.append(ValidationIssue(rel, "'tags' must be a list of strings."))

    if not body.strip():
        issues.append(ValidationIssue(rel, "Inbox Markdown body must not be empty."))

    return (entry_id if isinstance(entry_id, str) else None), issues


def validate_repo(repo_root: Path) -> ValidationResult:
    """Validate all canonical memory files and inbox entries in the repository."""
    result = ValidationResult()
    seen_ids: dict[str, str] = {}

    for namespace in NAMESPACES:
        ns_dir = repo_root / namespace
        if not ns_dir.is_dir():
            result.issues.append(ValidationIssue(namespace, f"Missing required namespace directory '{namespace}/'."))
            continue

        for category in ALL_CATEGORIES:
            cat_dir = ns_dir / category
            if not cat_dir.is_dir():
                result.issues.append(
                    ValidationIssue(f"{namespace}/{category}", f"Missing category directory '{namespace}/{category}/'.")
                )

        for md_file in sorted(ns_dir.rglob("*.md")):
            result.files_checked += 1
            doc_id, file_issues = validate_canonical_file(md_file, repo_root)
            result.issues.extend(file_issues)
            if doc_id:
                rel = md_file.relative_to(repo_root).as_posix()
                if doc_id in seen_ids:
                    result.issues.append(
                        ValidationIssue(rel, f"Duplicate id {doc_id!r} (already defined in {seen_ids[doc_id]}).")
                    )
                else:
                    seen_ids[doc_id] = rel

    inbox_dir = repo_root / "inbox"
    if not inbox_dir.is_dir():
        result.issues.append(ValidationIssue("inbox", "Missing required 'inbox/' directory."))
    else:
        for md_file in sorted(inbox_dir.rglob("*.md")):
            result.files_checked += 1
            entry_id, file_issues = validate_inbox_file(md_file, repo_root)
            result.issues.extend(file_issues)
            if entry_id:
                rel = md_file.relative_to(repo_root).as_posix()
                if entry_id in seen_ids:
                    result.issues.append(
                        ValidationIssue(rel, f"Duplicate id {entry_id!r} (already defined in {seen_ids[entry_id]}).")
                    )
                else:
                    seen_ids[entry_id] = rel

    return result
