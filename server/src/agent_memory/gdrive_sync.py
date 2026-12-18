"""Google Drive Hot-layer mirror and Inbox sweep for mobile & Gemini Gems."""

from __future__ import annotations

import datetime as dt
import hashlib
import io
import os
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from .config import ALL_CATEGORIES, HOT_CATEGORIES, MemoryConfig, NAMESPACES
from .embeddings import create_embedding_provider
from .frontmatter import FrontmatterError, dump_frontmatter, parse_frontmatter
from .git_ops import has_remote, head_sha, is_git_repo, repo_lock, run_git
from .indexer import HybridIndex
from .redact import redact_text, scan_repo
from .schema import validate_repo

GDRIVE_SCOPES: tuple[str, ...] = ("https://www.googleapis.com/auth/drive",)
WORK_MIRROR_FOLDER = "Work (Hot Layer)"
PERSONAL_SHARED_MIRROR_FOLDER = "Personal & Shared (Hot Layer)"
INBOX_FOLDER = "Inbox"
PROCESSED_FOLDER = "Processed"

FOLDER_MIME = "application/vnd.google-apps.folder"
GDOC_MIME = "application/vnd.google-apps.document"
INBOX_SUPPORTED_MIMES = {GDOC_MIME, "text/plain", "text/markdown", "text/x-markdown"}

DIRECTIVE_LINE_RE = re.compile(r"^(namespace|category|tags)\s*:\s*(.+)$", re.IGNORECASE)
PREFIX_NS_RE = re.compile(r"^\[(work|personal|shared)\]\s*", re.IGNORECASE)


class DriveSyncError(RuntimeError):
    """Raised when Google Drive OAuth, account verification, or sync fails."""


@dataclass(frozen=True)
class DriveItem:
    """Metadata for a single file or folder in Google Drive."""

    file_id: str
    name: str
    mime_type: str
    modified_time: str = ""
    app_properties: dict[str, str] | None = None


@dataclass(frozen=True)
class DriveSyncResult:
    """Summary of a Google Drive Hot-layer mirror and Inbox sweep run."""

    status: str  # "ok" | "dry_run" | "unconfigured" | "error"
    account: str
    hot_uploaded: int
    hot_skipped: int
    hot_removed: int
    inbox_swept: int
    inbox_paths: tuple[str, ...]
    commit_sha: str | None
    message: str | None = None


class DriveBackend(Protocol):
    """Abstract Google Drive backend interface for real API and offline test mocks."""

    def get_authenticated_email(self) -> str | None:
        ...

    def ensure_folder(self, parent_id: str | None, name: str) -> str:
        ...

    def list_children(self, folder_id: str) -> list[DriveItem]:
        ...

    def upsert_markdown(
        self,
        parent_id: str,
        name: str,
        content: str,
        content_sha256: str,
        rel_path: str,
        existing_file_id: str | None = None,
    ) -> str:
        ...

    def trash_file(self, file_id: str) -> None:
        ...

    def download_text(self, item: DriveItem) -> str:
        ...

    def move_file(self, file_id: str, old_parent_id: str, new_parent_id: str) -> None:
        ...


def _escape_drive_query(value: str) -> str:
    return value.replace("\\", "\\\\").replace("'", "\\'")


def _save_credentials_json(creds: Any, token_path: Path) -> None:
    token_path.parent.mkdir(parents=True, exist_ok=True)
    token_path.write_text(creds.to_json(), encoding="utf-8")
    os.chmod(token_path, 0o600)


class GoogleDriveBackend:
    """Google Drive API v3 backend backed by OAuth 2.0 user credentials."""

    def __init__(self, token_path: Path) -> None:
        from google.auth.transport.requests import Request  # type: ignore
        from google.oauth2.credentials import Credentials  # type: ignore
        from googleapiclient.discovery import build  # type: ignore

        if not token_path.is_file():
            raise DriveSyncError(f"Google Drive token file not found: {token_path}")

        creds = Credentials.from_authorized_user_file(str(token_path), scopes=list(GDRIVE_SCOPES))
        if not creds.valid:
            if creds.expired and creds.refresh_token:
                creds.refresh(Request())
                _save_credentials_json(creds, token_path)
            else:
                raise DriveSyncError(
                    "Google Drive OAuth token is invalid or expired without a refresh token. "
                    "Re-run 'agent-memory gdrive-auth'."
                )

        self._service = build("drive", "v3", credentials=creds, cache_discovery=False)

    def get_authenticated_email(self) -> str | None:
        info = self._service.about().get(fields="user(emailAddress)").execute()
        user = info.get("user") if isinstance(info, dict) else None
        email = user.get("emailAddress") if isinstance(user, dict) else None
        return str(email).strip() if email else None

    def ensure_folder(self, parent_id: str | None, name: str) -> str:
        parent_clause = f"'{_escape_drive_query(parent_id)}' in parents" if parent_id else "'root' in parents"
        escaped_name = _escape_drive_query(name)
        query = (
            f"{parent_clause} and trashed = false and "
            f"mimeType = '{FOLDER_MIME}' and name = '{escaped_name}'"
        )
        res = (
            self._service.files()
            .list(q=query, spaces="drive", fields="files(id, name)", pageSize=5)
            .execute()
        )
        files = res.get("files", [])
        if files:
            return str(files[0]["id"])

        metadata: dict[str, Any] = {"name": name, "mimeType": FOLDER_MIME}
        if parent_id:
            metadata["parents"] = [parent_id]
        created = self._service.files().create(body=metadata, fields="id").execute()
        return str(created["id"])

    def list_children(self, folder_id: str) -> list[DriveItem]:
        items: list[DriveItem] = []
        page_token: str | None = None
        query = f"'{_escape_drive_query(folder_id)}' in parents and trashed = false"
        while True:
            kwargs: dict[str, Any] = {
                "q": query,
                "spaces": "drive",
                "fields": "nextPageToken, files(id, name, mimeType, modifiedTime, appProperties)",
                "pageSize": 200,
            }
            if page_token:
                kwargs["pageToken"] = page_token
            res = self._service.files().list(**kwargs).execute()
            for raw in res.get("files", []):
                raw_props = raw.get("appProperties") or {}
                items.append(
                    DriveItem(
                        file_id=str(raw["id"]),
                        name=str(raw["name"]),
                        mime_type=str(raw.get("mimeType") or ""),
                        modified_time=str(raw.get("modifiedTime") or ""),
                        app_properties={str(k): str(v) for k, v in raw_props.items()},
                    )
                )
            page_token = res.get("nextPageToken")
            if not page_token:
                break
        return items

    def upsert_markdown(
        self,
        parent_id: str,
        name: str,
        content: str,
        content_sha256: str,
        rel_path: str,
        existing_file_id: str | None = None,
    ) -> str:
        from googleapiclient.http import MediaInMemoryUpload  # type: ignore

        media = MediaInMemoryUpload(
            content.encode("utf-8"),
            mimetype="text/markdown",
            resumable=False,
        )
        props = {
            "agent_memory_sha256": content_sha256,
            "agent_memory_rel_path": rel_path,
        }
        if existing_file_id:
            updated = (
                self._service.files()
                .update(
                    fileId=existing_file_id,
                    body={"name": name, "appProperties": props},
                    media_body=media,
                    fields="id",
                )
                .execute()
            )
            return str(updated["id"])

        created = (
            self._service.files()
            .create(
                body={"name": name, "parents": [parent_id], "appProperties": props},
                media_body=media,
                fields="id",
            )
            .execute()
        )
        return str(created["id"])

    def trash_file(self, file_id: str) -> None:
        self._service.files().update(fileId=file_id, body={"trashed": True}).execute()

    def download_text(self, item: DriveItem) -> str:
        from googleapiclient.http import MediaIoBaseDownload  # type: ignore

        buf = io.BytesIO()
        if item.mime_type == GDOC_MIME:
            request = self._service.files().export_media(fileId=item.file_id, mimeType="text/plain")
        else:
            request = self._service.files().get_media(fileId=item.file_id)

        downloader = MediaIoBaseDownload(buf, request)
        done = False
        while not done:
            _, done = downloader.next_chunk()
        return buf.getvalue().decode("utf-8-sig", errors="replace")

    def move_file(self, file_id: str, old_parent_id: str, new_parent_id: str) -> None:
        self._service.files().update(
            fileId=file_id,
            addParents=new_parent_id,
            removeParents=old_parent_id,
            fields="id, parents",
        ).execute()


def authenticate_gdrive(config: MemoryConfig, *, port: int = 0) -> str:
    """Run interactive OAuth 2.0 browser flow and verify configured Google account."""
    secret_path = config.resolved_gdrive_client_secret_path
    if not secret_path.is_file():
        raise DriveSyncError(
            f"OAuth client secret JSON not found at {secret_path}. "
            "Download a Desktop App OAuth client JSON from Google Cloud Console and save it there."
        )

    from google_auth_oauthlib.flow import InstalledAppFlow  # type: ignore
    from googleapiclient.discovery import build  # type: ignore

    flow = InstalledAppFlow.from_client_secrets_file(str(secret_path), scopes=list(GDRIVE_SCOPES))
    creds = flow.run_local_server(port=port)

    service = build("drive", "v3", credentials=creds, cache_discovery=False)
    info = service.about().get(fields="user(emailAddress)").execute()
    email = str((info.get("user") or {}).get("emailAddress") or "").strip()
    if email.lower() != config.google_account.strip().lower():
        raise DriveSyncError(
            f"Authenticated Google Drive account {email!r} does not match expected "
            f"{config.google_account!r}. Token was NOT saved."
        )

    _save_credentials_json(creds, config.resolved_gdrive_token_path)
    return email


def collect_hot_layer_files(
    repo_root: Path,
) -> tuple[dict[str, tuple[str, str]], dict[str, tuple[str, str]]]:
    """Collect active redacted Hot-layer files split into Work vs Personal & Shared maps."""
    work_files: dict[str, tuple[str, str]] = {}
    personal_shared_files: dict[str, tuple[str, str]] = {}

    for ns in NAMESPACES:
        for cat in HOT_CATEGORIES:
            cat_dir = repo_root / ns / cat
            if not cat_dir.is_dir():
                continue
            for md_path in sorted(cat_dir.rglob("*.md")):
                raw_text = md_path.read_text(encoding="utf-8")
                try:
                    meta, _ = parse_frontmatter(raw_text)
                except FrontmatterError:
                    continue
                if str(meta.get("status") or "") != "active":
                    continue

                redacted_text, _ = redact_text(raw_text)
                digest = hashlib.sha256(redacted_text.encode("utf-8")).hexdigest()
                rel_under_cat = md_path.relative_to(repo_root / ns).as_posix()
                if ns == "work":
                    work_files[rel_under_cat] = (redacted_text, digest)
                else:
                    personal_shared_files[f"{ns}/{rel_under_cat}"] = (redacted_text, digest)

    return work_files, personal_shared_files


def _walk_drive_files(
    backend: DriveBackend,
    folder_id: str,
    prefix: str = "",
) -> tuple[dict[str, tuple[str, DriveItem]], dict[str, str]]:
    """Return ({rel_path: (parent_id, DriveItem)}, {rel_dir: folder_id})."""
    files_map: dict[str, tuple[str, DriveItem]] = {}
    folders_map: dict[str, str] = {"": folder_id}

    for item in backend.list_children(folder_id):
        rel = f"{prefix}/{item.name}" if prefix else item.name
        if item.mime_type == FOLDER_MIME:
            folders_map[rel] = item.file_id
            sub_files, sub_folders = _walk_drive_files(backend, item.file_id, rel)
            files_map.update(sub_files)
            folders_map.update(sub_folders)
        else:
            files_map[rel] = (folder_id, item)

    return files_map, folders_map


def _ensure_drive_path(
    backend: DriveBackend,
    folders_map: dict[str, str],
    rel_dir: str,
) -> str:
    if not rel_dir:
        return folders_map[""]
    if rel_dir in folders_map:
        return folders_map[rel_dir]

    parts = rel_dir.split("/")
    cur_rel = ""
    parent_id = folders_map[""]
    for part in parts:
        cur_rel = f"{cur_rel}/{part}" if cur_rel else part
        if cur_rel not in folders_map:
            folders_map[cur_rel] = backend.ensure_folder(parent_id, part)
        parent_id = folders_map[cur_rel]
    return parent_id


def _sync_hot_mirror(
    backend: DriveBackend,
    mirror_folder_id: str,
    desired_files: dict[str, tuple[str, str]],
    *,
    dry_run: bool,
) -> tuple[int, int, int]:
    existing_files, folders_map = _walk_drive_files(backend, mirror_folder_id)
    uploaded = 0
    skipped = 0
    removed = 0

    for rel_path, (content, digest) in sorted(desired_files.items()):
        existing = existing_files.get(rel_path)
        if existing is not None:
            parent_id, item = existing
            props = item.app_properties or {}
            if props.get("agent_memory_sha256") == digest:
                skipped += 1
                continue
            if not dry_run:
                backend.upsert_markdown(
                    parent_id=parent_id,
                    name=item.name,
                    content=content,
                    content_sha256=digest,
                    rel_path=rel_path,
                    existing_file_id=item.file_id,
                )
            uploaded += 1
        else:
            if not dry_run:
                parent_rel = rel_path.rsplit("/", 1)[0] if "/" in rel_path else ""
                file_name = rel_path.rsplit("/", 1)[-1]
                parent_id = _ensure_drive_path(backend, folders_map, parent_rel)
                backend.upsert_markdown(
                    parent_id=parent_id,
                    name=file_name,
                    content=content,
                    content_sha256=digest,
                    rel_path=rel_path,
                )
            uploaded += 1

    for rel_path, (_, item) in sorted(existing_files.items()):
        if rel_path not in desired_files:
            if not dry_run:
                backend.trash_file(item.file_id)
            removed += 1

    return uploaded, skipped, removed


def _parse_inbox_note(
    raw_text: str,
    filename: str,
    folder_namespace: str | None,
) -> tuple[str, str, str, str, list[str], str]:
    """Parse optional directives from a Drive Inbox note and return staging fields."""
    lines = raw_text.replace("\r\n", "\n").splitlines()
    namespace = folder_namespace or "personal"
    confidence = "medium" if folder_namespace is None else "high"
    category = "journal"
    tags = ["gdrive-inbox"]

    body_start = 0
    while body_start < len(lines):
        stripped = lines[body_start].strip()
        if not stripped:
            body_start += 1
            continue
        match = DIRECTIVE_LINE_RE.match(stripped)
        if not match:
            break
        key = match.group(1).lower()
        val = match.group(2).strip()
        if key == "namespace" and val.lower() in NAMESPACES:
            namespace = val.lower()
            confidence = "high"
        elif key == "category" and val.lower() in ALL_CATEGORIES:
            category = val.lower()
        elif key == "tags":
            parsed_tags = [t.strip() for t in val.split(",") if t.strip()]
            tags.extend(parsed_tags)
        body_start += 1

    body = "\n".join(lines[body_start:]).strip()
    prefix_match = PREFIX_NS_RE.match(body)
    if prefix_match:
        namespace = prefix_match.group(1).lower()
        confidence = "high"
        body = body[prefix_match.end() :].strip()

    stem = Path(filename).stem.strip() or "drive-note"
    title = stem
    for line in body.splitlines():
        cleaned = line.strip()
        if cleaned.startswith("#"):
            heading = cleaned.lstrip("#").strip()
            if heading:
                title = heading
                break

    tags = list(dict.fromkeys(tags))
    return title, namespace, category, confidence, tags, body


def _is_inbox_candidate(item: DriveItem) -> bool:
    if item.mime_type == FOLDER_MIME:
        return False
    if item.mime_type in INBOX_SUPPORTED_MIMES:
        return True
    lowered = item.name.lower()
    return lowered.endswith(".md") or lowered.endswith(".txt")


def _sweep_drive_inbox(
    backend: DriveBackend,
    repo_root: Path,
    inbox_folder_id: str,
    *,
    dry_run: bool,
) -> list[tuple[str, str, DriveItem]]:
    """Download Drive Inbox notes into inbox/YYYY-MM-DD/ and return [(rel_path, parent_id, item)]."""
    candidates: list[tuple[str, str | None, DriveItem]] = []
    processed_folder_id: str | None = None

    for item in backend.list_children(inbox_folder_id):
        if item.mime_type == FOLDER_MIME:
            if item.name == PROCESSED_FOLDER:
                processed_folder_id = item.file_id
                continue
            if item.name.lower() in NAMESPACES:
                ns_name = item.name.lower()
                for sub_item in backend.list_children(item.file_id):
                    if _is_inbox_candidate(sub_item):
                        candidates.append((item.file_id, ns_name, sub_item))
            continue
        if _is_inbox_candidate(item):
            candidates.append((inbox_folder_id, None, item))

    if not candidates:
        return []

    if not dry_run and processed_folder_id is None:
        processed_folder_id = backend.ensure_folder(inbox_folder_id, PROCESSED_FOLDER)

    now = dt.datetime.now(dt.timezone.utc)
    date_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H%M%S")
    staged: list[tuple[str, str, DriveItem]] = []

    for parent_id, folder_ns, item in candidates:
        raw_text = backend.download_text(item)
        title, namespace, category, confidence, tags, body = _parse_inbox_note(
            raw_text,
            item.name,
            folder_ns,
        )
        if not body.strip():
            continue

        redacted_body, _ = redact_text(body)
        redacted_title, _ = redact_text(title)
        short_hex = uuid.uuid4().hex[:4]
        entry_id = f"inb_{now.strftime('%Y%m%d_%H%M%S')}_{short_hex}"
        rel_path = f"inbox/{date_str}/{time_str}-gdrive-inbox-{short_hex}.md"

        if not dry_run:
            target_path = repo_root / rel_path
            target_path.parent.mkdir(parents=True, exist_ok=True)
            meta: dict[str, Any] = {
                "id": entry_id,
                "title": redacted_title,
                "namespace": namespace,
                "suggested_category": category,
                "source_client": "gdrive-inbox",
                "captured_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "confidence": confidence,
                "is_transcript": False,
                "tags": tags,
            }
            target_path.write_text(dump_frontmatter(meta, redacted_body), encoding="utf-8")
            assert processed_folder_id is not None
            backend.move_file(item.file_id, parent_id, processed_folder_id)

        staged.append((rel_path, parent_id, item))

    return staged


def sync_gdrive(
    config: MemoryConfig,
    *,
    backend: DriveBackend | None = None,
    dry_run: bool = False,
    git_sync: bool = True,
    sync_hot: bool = True,
    sweep_inbox: bool = True,
    index: HybridIndex | None = None,
) -> DriveSyncResult:
    """Mirror Hot-layer Markdown files to Google Drive and sweep Drive Inbox notes."""
    token_path = config.resolved_gdrive_token_path
    if backend is None and not token_path.is_file():
        return DriveSyncResult(
            status="unconfigured",
            account=config.google_account,
            hot_uploaded=0,
            hot_skipped=0,
            hot_removed=0,
            inbox_swept=0,
            inbox_paths=(),
            commit_sha=None,
            message=(
                f"Google Drive OAuth token not found at {token_path}. "
                "Place gdrive-client-secret.json in state_dir and run 'agent-memory gdrive-auth'."
            ),
        )

    active_backend: DriveBackend = backend or GoogleDriveBackend(token_path)
    auth_email = active_backend.get_authenticated_email()
    if not auth_email or auth_email.strip().lower() != config.google_account.strip().lower():
        raise DriveSyncError(
            f"Google Drive account mismatch: authenticated {auth_email!r}, "
            f"expected {config.google_account!r}."
        )

    repo_root = config.repo_dir.resolve()
    with repo_lock(config.lock_path):
        root_id = active_backend.ensure_folder(None, config.gdrive_root_folder)

        hot_uploaded = 0
        hot_skipped = 0
        hot_removed = 0
        if sync_hot:
            work_files, personal_shared_files = collect_hot_layer_files(repo_root)
            work_root_id = active_backend.ensure_folder(root_id, WORK_MIRROR_FOLDER)
            ps_root_id = active_backend.ensure_folder(root_id, PERSONAL_SHARED_MIRROR_FOLDER)

            u1, s1, r1 = _sync_hot_mirror(backend=active_backend, mirror_folder_id=work_root_id, desired_files=work_files, dry_run=dry_run)
            u2, s2, r2 = _sync_hot_mirror(backend=active_backend, mirror_folder_id=ps_root_id, desired_files=personal_shared_files, dry_run=dry_run)
            hot_uploaded = u1 + u2
            hot_skipped = s1 + s2
            hot_removed = r1 + r2

        swept_rel_paths: list[str] = []
        commit_sha: str | None = None
        if sweep_inbox:
            inbox_root_id = active_backend.ensure_folder(root_id, INBOX_FOLDER)
            staged = _sweep_drive_inbox(active_backend, repo_root, inbox_root_id, dry_run=dry_run)
            swept_rel_paths = [rel for rel, _, _ in staged]

            if swept_rel_paths and not dry_run:
                val = validate_repo(repo_root)
                if not val.ok:
                    raise DriveSyncError(
                        "Post-sweep validation failed: "
                        + "; ".join(f"{i.path}: {i.message}" for i in val.issues[:5])
                    )
                secrets = scan_repo(repo_root)
                if secrets:
                    raise DriveSyncError(
                        f"Post-sweep secret scan detected {len(secrets)} potential secret(s)."
                    )

                owns_index = index is None
                active_index = index
                if active_index is None:
                    provider = create_embedding_provider(config)
                    active_index = HybridIndex(config.index_db_path, embedding_provider=provider)
                try:
                    for rel_path in swept_rel_paths:
                        active_index.index_file(
                            repo_root / rel_path,
                            repo_root=repo_root,
                            archive_dir=config.archive_dir,
                        )
                finally:
                    if owns_index and active_index is not None:
                        active_index.close()

                if git_sync and is_git_repo(repo_root):
                    run_git(repo_root, ["add", "--", *swept_rel_paths])
                    run_git(
                        repo_root,
                        [
                            "commit",
                            "-m",
                            f"inbox: sweep {len(swept_rel_paths)} note(s) from Google Drive",
                        ],
                    )
                    commit_sha = head_sha(repo_root)
                    if has_remote(repo_root, "origin"):
                        run_git(repo_root, ["push", "origin", "main"])

        return DriveSyncResult(
            status="dry_run" if dry_run else "ok",
            account=auth_email,
            hot_uploaded=hot_uploaded,
            hot_skipped=hot_skipped,
            hot_removed=hot_removed,
            inbox_swept=len(swept_rel_paths),
            inbox_paths=tuple(swept_rel_paths),
            commit_sha=commit_sha,
        )
