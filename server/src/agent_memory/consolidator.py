"""Nightly Gemini memory consolidator with deterministic Lane A / Lane B tiered autonomy."""

from __future__ import annotations

import datetime as dt
import json
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal, Protocol

from .config import (
    ALL_CATEGORIES,
    CONFIDENCE_LEVELS,
    HOT_CATEGORIES,
    MemoryConfig,
    NAMESPACES,
)
from .embeddings import create_embedding_provider
from .frontmatter import FrontmatterError, dump_frontmatter, parse_frontmatter
from .git_ops import (
    GitError,
    current_branch,
    has_remote,
    head_sha,
    is_git_repo,
    repo_lock,
    run_gh,
    run_git,
    sync_main_with_origin,
    working_tree_dirty,
)
from .indexer import HybridIndex
from .redact import redact_text, scan_repo
from .schema import validate_repo

INBOX_IDS_MARKER_RE = re.compile(r"<!--\s*agent-memory-inbox-ids:\s*([^>]+?)\s*-->")
SLUG_RE = re.compile(r"[^a-z0-9]+")
VALID_ACTIONS = ("create", "update", "supersede")


class ConsolidationError(RuntimeError):
    """Raised when consolidation planning, validation, or git operations fail."""


@dataclass(frozen=True)
class InboxEntry:
    """Parsed staging entry from inbox/YYYY-MM-DD/*.md."""

    entry_id: str
    rel_path: str
    namespace: str
    suggested_category: str
    title: str
    source_client: str
    captured_at: str
    confidence: str
    is_transcript: bool
    tags: tuple[str, ...]
    body: str


@dataclass(frozen=True)
class ExistingDocSummary:
    """Compact summary (plus optional body) of a canonical memory document."""

    doc_id: str
    rel_path: str
    namespace: str
    tier: str
    category: str
    status: str
    title: str
    summary: str
    tags: tuple[str, ...]
    updated_at: str
    body: str | None = None


@dataclass(frozen=True)
class PlannedAction:
    """Structured consolidation action produced by the LLM planner."""

    source_inbox_ids: tuple[str, ...]
    action: Literal["create", "update", "supersede"]
    target_path: str
    namespace: str
    category: str
    title: str
    summary: str
    tags: tuple[str, ...]
    body: str
    supersedes_path: str | None = None
    reason: str = ""
    confidence: str = "high"
    is_cross_namespace_move: bool = False


@dataclass(frozen=True)
class ConsolidationResult:
    """Summary of a nightly consolidation run."""

    run_id: str
    status: Literal["noop", "ok", "dry_run", "error"]
    model: str
    inbox_found: int
    inbox_processed: int
    skipped_pending_pr: int
    lane_a_actions: int
    lane_b_actions: int
    lane_a_commit: str | None
    lane_b_branch: str | None
    lane_b_pr_url: str | None
    error: str | None = None


class ConsolidationPlanner(Protocol):
    """Interface for planning consolidation actions from inbox entries."""

    model_name: str

    def plan(
        self,
        inbox_entries: list[InboxEntry],
        existing_docs: list[ExistingDocSummary],
    ) -> list[PlannedAction]:
        ...


PrCreator = Callable[[Path, str, str, str], str]


def _utc_now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def _utc_iso(ts: dt.datetime | None = None) -> str:
    return (ts or _utc_now()).strftime("%Y-%m-%dT%H:%M:%SZ")


def _slugify(value: str, fallback: str = "note") -> str:
    cleaned = SLUG_RE.sub("-", value.lower()).strip("-")
    return cleaned[:48].strip("-") or fallback


def _strip_code_fences(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def parse_plan_json(raw_text: str) -> list[PlannedAction]:
    """Parse strict JSON output from Gemini into PlannedAction objects."""
    cleaned = _strip_code_fences(raw_text)
    if not cleaned:
        raise ConsolidationError("Planner returned an empty response.")
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ConsolidationError(f"Planner returned invalid JSON: {exc}") from exc

    if isinstance(payload, dict):
        raw_actions = payload.get("actions")
    elif isinstance(payload, list):
        raw_actions = payload
    else:
        raise ConsolidationError("Planner JSON root must be an object with 'actions' or a list.")

    if not isinstance(raw_actions, list):
        raise ConsolidationError("Planner JSON 'actions' field must be a list.")

    actions: list[PlannedAction] = []
    for idx, item in enumerate(raw_actions):
        if not isinstance(item, dict):
            raise ConsolidationError(f"Action #{idx} must be a JSON object.")
        src_ids = item.get("source_inbox_ids") or []
        if not isinstance(src_ids, list):
            raise ConsolidationError(f"Action #{idx} 'source_inbox_ids' must be a list.")
        tags = item.get("tags") or []
        if not isinstance(tags, list):
            tags = [str(tags)]

        raw_target = str(item.get("target_path") or "").strip().lstrip("./").lstrip("/")
        raw_sup = item.get("supersedes_path")
        sup_path = (
            str(raw_sup).strip().lstrip("./").lstrip("/")
            if isinstance(raw_sup, str) and raw_sup.strip()
            else None
        )

        actions.append(
            PlannedAction(
                source_inbox_ids=tuple(str(x).strip() for x in src_ids if str(x).strip()),
                action=str(item.get("action") or "create").strip().lower(),  # type: ignore[arg-type]
                target_path=raw_target,
                namespace=str(item.get("namespace") or "").strip(),
                category=str(item.get("category") or "").strip(),
                title=str(item.get("title") or "").strip(),
                summary=str(item.get("summary") or "").strip(),
                tags=tuple(str(t).strip() for t in tags if str(t).strip()),
                body=str(item.get("body") or "").strip(),
                supersedes_path=sup_path,
                reason=str(item.get("reason") or "").strip(),
                confidence=str(item.get("confidence") or "high").strip().lower(),
                is_cross_namespace_move=bool(item.get("is_cross_namespace_move", False)),
            )
        )
    return actions


class GeminiConsolidationPlanner:
    """Gemini-backed consolidation planner using google-genai structured JSON output."""

    SYSTEM_INSTRUCTION = (
        "You are the nightly memory consolidator for Central Agent Memory. "
        "Convert raw inbox staging notes into clean, atomic canonical Markdown documents.\n"
        "Rules:\n"
        "1. Every input inbox entry ID must appear in at least one action's source_inbox_ids.\n"
        "2. Merge related inbox notes on the same topic when appropriate.\n"
        "3. For 'update', write the COMPLETE merged Markdown body (preserving prior facts unless updated).\n"
        "4. If an inbox note contradicts or replaces an existing decision or guidance doc, use "
        "action='supersede' with a new target_path and set supersedes_path to the existing doc's rel_path.\n"
        "5. For episodic logs (journal, meetings, research, transcripts), use dated paths like "
        "<namespace>/<category>/YYYY/YYYY-MM-DD-<slug>.md.\n"
        "6. For hot docs (guidance, people, projects, decisions), use clean paths like "
        "<namespace>/<category>/<slug>.md.\n"
        "7. Never fabricate facts or copy secrets/credentials.\n"
        "8. Output strict JSON matching: "
        '{"actions": [{"source_inbox_ids": [...], "action": "create|update|supersede", '
        '"target_path": "...", "namespace": "shared|personal|work", '
        '"category": "guidance|people|projects|decisions|journal|meetings|research|transcripts", '
        '"title": "...", "summary": "...", "tags": [...], "body": "...", '
        '"supersedes_path": null, "reason": "...", "confidence": "high|medium|low", '
        '"is_cross_namespace_move": false}]}.'
    )

    def __init__(self, api_key: str, model: str = "gemini-3.5-flash") -> None:
        self.api_key = api_key
        self.model_name = model
        self._client = None

    def _get_client(self):
        if self._client is None:
            from google import genai  # type: ignore

            self._client = genai.Client(api_key=self.api_key)
        return self._client

    def plan(
        self,
        inbox_entries: list[InboxEntry],
        existing_docs: list[ExistingDocSummary],
    ) -> list[PlannedAction]:
        from google.genai import types  # type: ignore

        prompt_payload = {
            "inbox_entries": [
                {
                    "entry_id": e.entry_id,
                    "rel_path": e.rel_path,
                    "namespace": e.namespace,
                    "suggested_category": e.suggested_category,
                    "title": e.title,
                    "source_client": e.source_client,
                    "captured_at": e.captured_at,
                    "confidence": e.confidence,
                    "is_transcript": e.is_transcript,
                    "tags": list(e.tags),
                    "body": e.body,
                }
                for e in inbox_entries
            ],
            "existing_canonical_docs": [
                {
                    "doc_id": d.doc_id,
                    "rel_path": d.rel_path,
                    "namespace": d.namespace,
                    "tier": d.tier,
                    "category": d.category,
                    "status": d.status,
                    "title": d.title,
                    "summary": d.summary,
                    "tags": list(d.tags),
                    "updated_at": d.updated_at,
                    **({"body": d.body} if d.body is not None else {}),
                }
                for d in existing_docs
            ],
        }
        client = self._get_client()
        resp = client.models.generate_content(
            model=self.model_name,
            contents=json.dumps(prompt_payload, ensure_ascii=False),
            config=types.GenerateContentConfig(
                system_instruction=self.SYSTEM_INSTRUCTION,
                temperature=0.1,
                response_mime_type="application/json",
            ),
        )
        raw_text = getattr(resp, "text", None) or ""
        return parse_plan_json(raw_text)


def classify_lane(
    action: PlannedAction,
    inbox_by_id: dict[str, InboxEntry],
) -> tuple[str, list[str]]:
    """Deterministically route an action to Lane A (auto-commit) or Lane B (GitHub PR)."""
    reasons: list[str] = []

    if action.category == "guidance" or "/guidance/" in f"/{action.target_path}":
        reasons.append("guidance_edit")

    for inbox_id in action.source_inbox_ids:
        entry = inbox_by_id.get(inbox_id)
        if entry is None:
            continue
        if entry.suggested_category == "guidance" and "guidance_source" not in reasons:
            reasons.append("guidance_source")
        if entry.namespace != action.namespace and "cross_namespace_move" not in reasons:
            reasons.append("cross_namespace_move")
        if entry.confidence == "low" and "low_confidence" not in reasons:
            reasons.append("low_confidence")

    if action.action == "supersede" or bool(action.supersedes_path):
        reasons.append("contradiction_supersede")

    if action.is_cross_namespace_move and "cross_namespace_move" not in reasons:
        reasons.append("cross_namespace_move")

    if action.confidence == "low" and "low_confidence" not in reasons:
        reasons.append("low_confidence")

    if action.category == "decisions" and action.action == "update":
        reasons.append("decision_modification")

    return ("B", reasons) if reasons else ("A", [])


def validate_planned_action(
    action: PlannedAction,
    repo_root: Path,
    inbox_by_id: dict[str, InboxEntry],
) -> None:
    """Validate path safety, schema compatibility, and source references for a PlannedAction."""
    if not action.source_inbox_ids:
        raise ConsolidationError(f"Action targeting {action.target_path!r} has empty source_inbox_ids.")
    unknown_ids = [iid for iid in action.source_inbox_ids if iid not in inbox_by_id]
    if unknown_ids:
        raise ConsolidationError(f"Action references unknown inbox ID(s): {unknown_ids}")

    if action.action not in VALID_ACTIONS:
        raise ConsolidationError(f"Unsupported action {action.action!r}; expected {VALID_ACTIONS}.")
    if action.namespace not in NAMESPACES:
        raise ConsolidationError(f"Invalid namespace {action.namespace!r}.")
    if action.category not in ALL_CATEGORIES:
        raise ConsolidationError(f"Invalid category {action.category!r}.")
    if action.confidence not in CONFIDENCE_LEVELS:
        raise ConsolidationError(f"Invalid confidence {action.confidence!r}.")

    rel = action.target_path
    if not rel or rel.startswith(("/", "\\")) or "\\" in rel:
        raise ConsolidationError(f"Unsafe target_path {rel!r}.")
    parts = Path(rel).parts
    if ".." in parts or len(parts) < 3 or not rel.endswith(".md"):
        raise ConsolidationError(
            f"target_path {rel!r} must be '<namespace>/<category>/.../<slug>.md'."
        )
    if parts[0] != action.namespace or parts[1] != action.category:
        raise ConsolidationError(
            f"target_path {rel!r} does not match namespace={action.namespace!r}, category={action.category!r}."
        )
    resolved_root = repo_root.resolve()
    resolved_target = (resolved_root / rel).resolve()
    if not resolved_target.is_relative_to(resolved_root):
        raise ConsolidationError(f"target_path escapes repository root: {rel!r}.")

    if not action.title.strip():
        raise ConsolidationError(f"Action for {rel!r} has empty title.")
    if not action.summary.strip():
        raise ConsolidationError(f"Action for {rel!r} has empty summary.")
    if not action.body.strip():
        raise ConsolidationError(f"Action for {rel!r} has empty body.")

    if action.action == "supersede":
        if not action.supersedes_path:
            raise ConsolidationError(f"Supersede action for {rel!r} requires supersedes_path.")
        sup_rel = action.supersedes_path
        if sup_rel == rel:
            raise ConsolidationError(f"supersedes_path cannot equal target_path ({rel!r}).")
        sup_parts = Path(sup_rel).parts
        if ".." in sup_parts or sup_rel.startswith("/") or not sup_rel.endswith(".md"):
            raise ConsolidationError(f"Unsafe supersedes_path {sup_rel!r}.")
        sup_file = (resolved_root / sup_rel).resolve()
        if not sup_file.is_relative_to(resolved_root) or not sup_file.is_file():
            raise ConsolidationError(f"supersedes_path does not exist on disk: {sup_rel!r}.")


def _load_inbox_entries(repo_root: Path) -> list[InboxEntry]:
    inbox_dir = repo_root / "inbox"
    if not inbox_dir.is_dir():
        return []
    entries: list[InboxEntry] = []
    for md_path in sorted(inbox_dir.rglob("*.md")):
        rel = md_path.relative_to(repo_root).as_posix()
        try:
            meta, body = parse_frontmatter(md_path.read_text(encoding="utf-8"))
        except FrontmatterError:
            continue
        entry_id = str(meta.get("id") or f"inb:{rel}")
        raw_tags = meta.get("tags") if isinstance(meta.get("tags"), list) else []
        entries.append(
            InboxEntry(
                entry_id=entry_id,
                rel_path=rel,
                namespace=str(meta.get("namespace") or "shared"),
                suggested_category=str(meta.get("suggested_category") or "journal"),
                title=str(meta.get("title") or md_path.stem),
                source_client=str(meta.get("source_client") or "unknown"),
                captured_at=str(meta.get("captured_at") or _utc_iso()),
                confidence=str(meta.get("confidence") or "high"),
                is_transcript=bool(meta.get("is_transcript", False)),
                tags=tuple(str(t) for t in raw_tags),
                body=body.strip(),
            )
        )
    return entries


def _load_existing_docs(repo_root: Path) -> list[ExistingDocSummary]:
    docs: list[ExistingDocSummary] = []
    hot_candidates: list[ExistingDocSummary] = []

    for ns in NAMESPACES:
        ns_dir = repo_root / ns
        if not ns_dir.is_dir():
            continue
        for md_path in sorted(ns_dir.rglob("*.md")):
            rel = md_path.relative_to(repo_root).as_posix()
            try:
                meta, body = parse_frontmatter(md_path.read_text(encoding="utf-8"))
            except FrontmatterError:
                continue
            status = str(meta.get("status") or "active")
            if status != "active":
                continue
            category = str(meta.get("category") or md_path.relative_to(ns_dir).parts[0])
            tier = str(meta.get("tier") or ("hot" if category in HOT_CATEGORIES else "cold"))
            raw_tags = meta.get("tags") if isinstance(meta.get("tags"), list) else []
            doc = ExistingDocSummary(
                doc_id=str(meta.get("id") or f"doc:{rel}"),
                rel_path=rel,
                namespace=str(meta.get("namespace") or ns),
                tier=tier,
                category=category,
                status=status,
                title=str(meta.get("title") or md_path.stem),
                summary=str(meta.get("summary") or ""),
                tags=tuple(str(t) for t in raw_tags),
                updated_at=str(meta.get("updated_at") or ""),
                body=body.strip() if category == "guidance" else None,
            )
            if category == "guidance":
                docs.append(doc)
            elif tier == "hot":
                hot_candidates.append((doc, body.strip()))  # type: ignore[arg-type]
            else:
                docs.append(doc)

    # Include bodies for the 20 most recently updated hot people/projects/decisions docs.
    hot_candidates.sort(key=lambda item: item[0].updated_at, reverse=True)  # type: ignore[index]
    for idx, item in enumerate(hot_candidates):
        doc, body_text = item  # type: ignore[misc]
        if idx < 20:
            docs.append(
                ExistingDocSummary(
                    doc_id=doc.doc_id,
                    rel_path=doc.rel_path,
                    namespace=doc.namespace,
                    tier=doc.tier,
                    category=doc.category,
                    status=doc.status,
                    title=doc.title,
                    summary=doc.summary,
                    tags=doc.tags,
                    updated_at=doc.updated_at,
                    body=body_text[:4000],
                )
            )
        else:
            docs.append(doc)

    return docs


def list_pending_pr_inbox_ids(repo_dir: Path) -> set[str]:
    """Query open Lane B PRs via gh CLI and collect already-staged inbox entry IDs."""
    if not is_git_repo(repo_dir) or not has_remote(repo_dir, "origin"):
        return set()
    try:
        proc = run_gh(
            repo_dir,
            ["pr", "list", "--state", "open", "--json", "headRefName,body"],
            check=False,
            timeout=30,
        )
    except (OSError, GitError):
        return set()
    if proc.returncode != 0 or not proc.stdout.strip():
        return set()
    try:
        prs = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return set()

    pending: set[str] = set()
    if not isinstance(prs, list):
        return pending
    for pr in prs:
        if not isinstance(pr, dict):
            continue
        head_ref = str(pr.get("headRefName") or "")
        if not head_ref.startswith("consolidate/lane-b-"):
            continue
        body = str(pr.get("body") or "")
        for match in INBOX_IDS_MARKER_RE.finditer(body):
            for raw_id in match.group(1).split(","):
                cleaned = raw_id.strip()
                if cleaned:
                    pending.add(cleaned)
    return pending


def _snapshot_files(repo_root: Path, rel_paths: list[str]) -> dict[str, bytes | None]:
    snapshot: dict[str, bytes | None] = {}
    for rel in rel_paths:
        target = repo_root / rel
        snapshot[rel] = target.read_bytes() if target.is_file() else None
    return snapshot


def _restore_snapshot(repo_root: Path, snapshot: dict[str, bytes | None]) -> None:
    for rel, content in snapshot.items():
        target = repo_root / rel
        if content is None:
            if target.exists():
                target.unlink()
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)


def _prune_empty_inbox_dirs(repo_root: Path) -> None:
    inbox_dir = repo_root / "inbox"
    if not inbox_dir.is_dir():
        return
    for child in sorted(inbox_dir.iterdir()):
        if child.is_dir() and not any(child.iterdir()):
            child.rmdir()


def _apply_actions(
    repo_root: Path,
    actions: list[PlannedAction],
    inbox_by_id: dict[str, InboxEntry],
    delete_inbox_ids: set[str],
    now_iso: str,
) -> list[str]:
    """Write canonical docs, update superseded docs, and delete processed inbox files."""
    touched_rel_paths: list[str] = []

    for action in actions:
        target_path = repo_root / action.target_path
        target_path.parent.mkdir(parents=True, exist_ok=True)

        existing_meta: dict[str, Any] = {}
        if target_path.is_file():
            try:
                existing_meta, _ = parse_frontmatter(target_path.read_text(encoding="utf-8"))
            except FrontmatterError:
                existing_meta = {}

        redacted_title, _ = redact_text(action.title.strip())
        redacted_summary, _ = redact_text(action.summary.strip())
        redacted_body, _ = redact_text(action.body.strip())

        if action.action == "update" and existing_meta.get("id"):
            doc_id = str(existing_meta["id"])
            created_at = str(existing_meta.get("created_at") or now_iso)
            existing_sources = (
                list(existing_meta.get("sources"))
                if isinstance(existing_meta.get("sources"), list)
                else []
            )
            existing_tags = (
                list(existing_meta.get("tags"))
                if isinstance(existing_meta.get("tags"), list)
                else []
            )
        else:
            slug = _slugify(target_path.stem)
            doc_id = f"mem_{action.namespace}_{slug}_{uuid.uuid4().hex[:6]}"
            created_at = now_iso
            existing_sources = []
            existing_tags = []

        new_sources = [f"inbox:{iid}" for iid in action.source_inbox_ids]
        merged_sources = list(dict.fromkeys([str(s) for s in existing_sources] + new_sources))
        merged_tags = list(dict.fromkeys([str(t) for t in existing_tags] + list(action.tags)))
        tier = "hot" if action.category in HOT_CATEGORIES else "cold"

        meta: dict[str, Any] = {
            "id": doc_id,
            "title": redacted_title,
            "namespace": action.namespace,
            "tier": tier,
            "category": action.category,
            "status": "active",
            "superseded_by": None,
            "tags": merged_tags,
            "created_at": created_at,
            "updated_at": now_iso,
            "sources": merged_sources,
            "archive_path": None,
            "summary": redacted_summary,
        }
        target_path.write_text(dump_frontmatter(meta, redacted_body), encoding="utf-8")
        touched_rel_paths.append(action.target_path)

        if action.action == "supersede" and action.supersedes_path:
            sup_path = repo_root / action.supersedes_path
            sup_meta, sup_body = parse_frontmatter(sup_path.read_text(encoding="utf-8"))
            sup_meta["status"] = "superseded"
            sup_meta["superseded_by"] = doc_id
            sup_meta["updated_at"] = now_iso
            sup_path.write_text(dump_frontmatter(sup_meta, sup_body), encoding="utf-8")
            touched_rel_paths.append(action.supersedes_path)

    for iid in sorted(delete_inbox_ids):
        entry = inbox_by_id.get(iid)
        if entry is None:
            continue
        inbox_file = repo_root / entry.rel_path
        if inbox_file.is_file():
            inbox_file.unlink()
            touched_rel_paths.append(entry.rel_path)

    _prune_empty_inbox_dirs(repo_root)
    return list(dict.fromkeys(touched_rel_paths))


def _append_audit_log(repo_root: Path, record: dict[str, Any]) -> str:
    rel = "meta/consolidation-runs.jsonl"
    audit_path = repo_root / rel
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with audit_path.open("a", encoding="utf-8") as fh:
        fh.write(line)
    return rel


def _create_github_pr(repo_dir: Path, branch_name: str, title: str, body: str) -> str:
    if not has_remote(repo_dir, "origin"):
        return f"local://{branch_name}"
    proc = run_gh(
        repo_dir,
        [
            "pr",
            "create",
            "--base",
            "main",
            "--head",
            branch_name,
            "--title",
            title,
            "--body",
            body,
        ],
        timeout=60,
    )
    return proc.stdout.strip() or f"branch://{branch_name}"


def _build_lane_b_pr_body(
    run_id: str,
    lane_b_items: list[tuple[PlannedAction, list[str]]],
    inbox_ids: list[str],
) -> str:
    lines = [
        f"Nightly consolidation run `{run_id}` routed {len(lane_b_items)} item(s) to **Lane B** for human review.",
        "",
        "### Proposed Changes",
    ]
    for action, reasons in lane_b_items:
        reasons_str = ", ".join(reasons)
        lines.append(
            f"- `{action.action}` **{action.target_path}** ({reasons_str})"
            + (f" — supersedes `{action.supersedes_path}`" if action.supersedes_path else "")
        )
        if action.reason:
            lines.append(f"  - Rationale: {action.reason}")
    lines.extend(
        [
            "",
            f"<!-- agent-memory-inbox-ids: {','.join(sorted(inbox_ids))} -->",
        ]
    )
    return "\n".join(lines)


def run_consolidation(
    config: MemoryConfig,
    *,
    planner: ConsolidationPlanner | None = None,
    dry_run: bool = False,
    git_sync: bool = True,
    pending_pr_inbox_ids: set[str] | None = None,
    pr_creator: PrCreator | None = None,
    index: HybridIndex | None = None,
) -> ConsolidationResult:
    """Run nightly consolidation: plan with Gemini, apply Lane A to main, open Lane B PR."""
    repo_root = config.repo_dir.resolve()
    now = _utc_now()
    now_iso = _utc_iso(now)
    run_id = f"{now.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    active_planner: ConsolidationPlanner = planner or GeminiConsolidationPlanner(
        api_key=config.gemini_api_key,
        model=config.consolidation_model,
    )

    if planner is None and not config.gemini_api_key:
        return ConsolidationResult(
            run_id=run_id,
            status="error",
            model=active_planner.model_name,
            inbox_found=0,
            inbox_processed=0,
            skipped_pending_pr=0,
            lane_a_actions=0,
            lane_b_actions=0,
            lane_a_commit=None,
            lane_b_branch=None,
            lane_b_pr_url=None,
            error="GEMINI_API_KEY is required for live consolidation.",
        )

    with repo_lock(config.lock_path):
        if git_sync and not dry_run and is_git_repo(repo_root):
            branch = current_branch(repo_root)
            if branch != "main":
                return ConsolidationResult(
                    run_id=run_id,
                    status="error",
                    model=active_planner.model_name,
                    inbox_found=0,
                    inbox_processed=0,
                    skipped_pending_pr=0,
                    lane_a_actions=0,
                    lane_b_actions=0,
                    lane_a_commit=None,
                    lane_b_branch=None,
                    lane_b_pr_url=None,
                    error=f"Expected branch 'main', found {branch!r}.",
                )
            if working_tree_dirty(repo_root):
                return ConsolidationResult(
                    run_id=run_id,
                    status="error",
                    model=active_planner.model_name,
                    inbox_found=0,
                    inbox_processed=0,
                    skipped_pending_pr=0,
                    lane_a_actions=0,
                    lane_b_actions=0,
                    lane_a_commit=None,
                    lane_b_branch=None,
                    lane_b_pr_url=None,
                    error="Working tree has uncommitted changes; aborting consolidation.",
                )
            sync_res = sync_main_with_origin(repo_root, push_ahead=False)
            if sync_res["warning"]:
                return ConsolidationResult(
                    run_id=run_id,
                    status="error",
                    model=active_planner.model_name,
                    inbox_found=0,
                    inbox_processed=0,
                    skipped_pending_pr=0,
                    lane_a_actions=0,
                    lane_b_actions=0,
                    lane_a_commit=None,
                    lane_b_branch=None,
                    lane_b_pr_url=None,
                    error=str(sync_res["warning"]),
                )

        all_inbox = _load_inbox_entries(repo_root)
        if pending_pr_inbox_ids is not None:
            pending_ids = set(pending_pr_inbox_ids)
        elif git_sync:
            pending_ids = list_pending_pr_inbox_ids(repo_root)
        else:
            pending_ids = set()

        active_inbox = [entry for entry in all_inbox if entry.entry_id not in pending_ids]
        skipped_pending = len(all_inbox) - len(active_inbox)

        if not active_inbox:
            return ConsolidationResult(
                run_id=run_id,
                status="noop",
                model=active_planner.model_name,
                inbox_found=len(all_inbox),
                inbox_processed=0,
                skipped_pending_pr=skipped_pending,
                lane_a_actions=0,
                lane_b_actions=0,
                lane_a_commit=None,
                lane_b_branch=None,
                lane_b_pr_url=None,
            )

        inbox_by_id = {entry.entry_id: entry for entry in active_inbox}
        existing_docs = _load_existing_docs(repo_root)

        try:
            planned_actions = active_planner.plan(active_inbox, existing_docs)
            for action in planned_actions:
                validate_planned_action(action, repo_root, inbox_by_id)
        except Exception as exc:
            return ConsolidationResult(
                run_id=run_id,
                status="error",
                model=active_planner.model_name,
                inbox_found=len(all_inbox),
                inbox_processed=len(active_inbox),
                skipped_pending_pr=skipped_pending,
                lane_a_actions=0,
                lane_b_actions=0,
                lane_a_commit=None,
                lane_b_branch=None,
                lane_b_pr_url=None,
                error=str(exc),
            )

        lane_a: list[PlannedAction] = []
        lane_b: list[tuple[PlannedAction, list[str]]] = []
        for action in planned_actions:
            lane, reasons = classify_lane(action, inbox_by_id)
            if lane == "B":
                lane_b.append((action, reasons))
            else:
                lane_a.append(action)

        if dry_run:
            return ConsolidationResult(
                run_id=run_id,
                status="dry_run",
                model=active_planner.model_name,
                inbox_found=len(all_inbox),
                inbox_processed=len(active_inbox),
                skipped_pending_pr=skipped_pending,
                lane_a_actions=len(lane_a),
                lane_b_actions=len(lane_b),
                lane_a_commit=None,
                lane_b_branch=None,
                lane_b_pr_url=None,
            )

        lane_a_inbox_ids = {iid for a in lane_a for iid in a.source_inbox_ids}
        lane_b_inbox_ids = {iid for a, _ in lane_b for iid in a.source_inbox_ids}
        lane_a_delete_ids = lane_a_inbox_ids - lane_b_inbox_ids

        lane_a_commit: str | None = None
        lane_b_branch: str | None = None
        lane_b_pr_url: str | None = None
        audit_written = False

        # Step 1: Execute Lane A directly on main.
        if lane_a:
            candidate_paths = (
                [a.target_path for a in lane_a]
                + [inbox_by_id[iid].rel_path for iid in lane_a_delete_ids if iid in inbox_by_id]
                + ["meta/consolidation-runs.jsonl"]
            )
            snapshot = _snapshot_files(repo_root, candidate_paths)
            try:
                _apply_actions(repo_root, lane_a, inbox_by_id, lane_a_delete_ids, now_iso)
                val = validate_repo(repo_root)
                if not val.ok:
                    raise ConsolidationError(
                        "Lane A validation failed: "
                        + "; ".join(f"{i.path}: {i.message}" for i in val.issues[:5])
                    )
                secrets = scan_repo(repo_root)
                if secrets:
                    raise ConsolidationError(
                        f"Lane A secret scan detected {len(secrets)} potential secret(s)."
                    )

                if not lane_b:
                    _append_audit_log(
                        repo_root,
                        {
                            "run_id": run_id,
                            "timestamp": now_iso,
                            "model": active_planner.model_name,
                            "inbox_processed": len(active_inbox),
                            "skipped_pending_pr": skipped_pending,
                            "lane_a_actions": len(lane_a),
                            "lane_b_actions": 0,
                            "lane_b_branch": None,
                            "lane_b_pr_url": None,
                        },
                    )
                    audit_written = True

                if git_sync and is_git_repo(repo_root):
                    run_git(repo_root, ["add", "-A"])
                    run_git(
                        repo_root,
                        [
                            "commit",
                            "-m",
                            f"consolidate: lane-a {run_id} ({len(lane_a)} action(s))",
                        ],
                    )
                    lane_a_commit = head_sha(repo_root)
            except Exception as exc:
                _restore_snapshot(repo_root, snapshot)
                return ConsolidationResult(
                    run_id=run_id,
                    status="error",
                    model=active_planner.model_name,
                    inbox_found=len(all_inbox),
                    inbox_processed=len(active_inbox),
                    skipped_pending_pr=skipped_pending,
                    lane_a_actions=len(lane_a),
                    lane_b_actions=len(lane_b),
                    lane_a_commit=None,
                    lane_b_branch=None,
                    lane_b_pr_url=None,
                    error=str(exc),
                )

        # Step 2: Execute Lane B on a review branch and open a GitHub PR.
        if lane_b and git_sync and is_git_repo(repo_root):
            branch_name = f"consolidate/lane-b-{now.strftime('%Y-%m-%d')}-{run_id.split('_')[-1]}"
            lane_b_only_actions = [a for a, _ in lane_b]
            try:
                run_git(repo_root, ["checkout", "-b", branch_name])
                _apply_actions(
                    repo_root,
                    lane_b_only_actions,
                    inbox_by_id,
                    lane_b_inbox_ids,
                    now_iso,
                )
                val_b = validate_repo(repo_root)
                if not val_b.ok:
                    raise ConsolidationError(
                        "Lane B validation failed: "
                        + "; ".join(f"{i.path}: {i.message}" for i in val_b.issues[:5])
                    )
                secrets_b = scan_repo(repo_root)
                if secrets_b:
                    raise ConsolidationError(
                        f"Lane B secret scan detected {len(secrets_b)} potential secret(s)."
                    )

                run_git(repo_root, ["add", "-A"])
                run_git(
                    repo_root,
                    [
                        "commit",
                        "-m",
                        f"consolidate(lane-b): {run_id} ({len(lane_b)} action(s))",
                    ],
                )
                if has_remote(repo_root, "origin"):
                    run_git(repo_root, ["push", "-u", "origin", branch_name])

                pr_title = f"Memory Consolidation (Lane B): {now.strftime('%Y-%m-%d')} ({len(lane_b)} item(s))"
                pr_body = _build_lane_b_pr_body(run_id, lane_b, list(lane_b_inbox_ids))
                creator = pr_creator or _create_github_pr
                lane_b_pr_url = creator(repo_root, branch_name, pr_title, pr_body)
                lane_b_branch = branch_name
                run_git(repo_root, ["checkout", "main"])
            except Exception as exc:
                run_git(repo_root, ["reset", "--hard", "HEAD"], check=False)
                run_git(repo_root, ["clean", "-fd"], check=False)
                run_git(repo_root, ["checkout", "main"], check=False)
                run_git(repo_root, ["branch", "-D", branch_name], check=False)
                return ConsolidationResult(
                    run_id=run_id,
                    status="error",
                    model=active_planner.model_name,
                    inbox_found=len(all_inbox),
                    inbox_processed=len(active_inbox),
                    skipped_pending_pr=skipped_pending,
                    lane_a_actions=len(lane_a),
                    lane_b_actions=len(lane_b),
                    lane_a_commit=lane_a_commit,
                    lane_b_branch=None,
                    lane_b_pr_url=None,
                    error=str(exc),
                )

        # Step 3: Ensure audit log is recorded on main and push main to origin.
        if not audit_written and (lane_a or lane_b):
            _append_audit_log(
                repo_root,
                {
                    "run_id": run_id,
                    "timestamp": now_iso,
                    "model": active_planner.model_name,
                    "inbox_processed": len(active_inbox),
                    "skipped_pending_pr": skipped_pending,
                    "lane_a_actions": len(lane_a),
                    "lane_b_actions": len(lane_b),
                    "lane_b_branch": lane_b_branch,
                    "lane_b_pr_url": lane_b_pr_url,
                },
            )
            if git_sync and is_git_repo(repo_root):
                run_git(repo_root, ["add", "--", "meta/consolidation-runs.jsonl"])
                run_git(repo_root, ["commit", "-m", f"meta: log consolidation run {run_id}"])

        if git_sync and is_git_repo(repo_root) and has_remote(repo_root, "origin"):
            run_git(repo_root, ["push", "origin", "main"])

        # Step 4: Incrementally re-index main so live MCP search sees all Lane A changes.
        owns_index = index is None
        active_index = index
        if active_index is None:
            provider = create_embedding_provider(config)
            active_index = HybridIndex(config.index_db_path, embedding_provider=provider)
        try:
            active_index.index_repo(repo_root, archive_dir=config.archive_dir)
        finally:
            if owns_index and active_index is not None:
                active_index.close()

        return ConsolidationResult(
            run_id=run_id,
            status="ok",
            model=active_planner.model_name,
            inbox_found=len(all_inbox),
            inbox_processed=len(active_inbox),
            skipped_pending_pr=skipped_pending,
            lane_a_actions=len(lane_a),
            lane_b_actions=len(lane_b),
            lane_a_commit=lane_a_commit,
            lane_b_branch=lane_b_branch,
            lane_b_pr_url=lane_b_pr_url,
        )
