"""Hybrid SQLite FTS5 + vector search index with incremental embedding cache."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import re
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .chunker import TextChunk, chunk_markdown
from .config import HOT_CATEGORIES, NAMESPACES
from .embeddings import (
    EmbeddingProvider,
    NullEmbeddingProvider,
    dot_product,
    l2_normalize,
    pack_vector,
    unpack_vector,
)
from .frontmatter import FrontmatterError, parse_frontmatter

TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


@dataclass(frozen=True)
class IndexStats:
    """Summary of an indexing pass."""

    indexed: int
    skipped: int
    deleted: int
    embeddings_computed: int
    embeddings_reused: int
    vec_backend: str


@dataclass(frozen=True)
class SearchHit:
    """Single deduplicated document hit from hybrid search."""

    doc_id: str
    path: str
    title: str
    namespace: str
    tier: str
    category: str
    status: str
    updated_at: str
    heading_path: str
    snippet: str
    score: float
    is_inbox: bool
    archive_path: str | None


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_iso_dt(value: str) -> dt.datetime | None:
    if not value:
        return None
    candidate = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        parsed = dt.datetime.fromisoformat(candidate)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=dt.timezone.utc)
        return parsed
    except ValueError:
        return None


def _make_snippet(content: str, max_chars: int = 420) -> str:
    collapsed = re.sub(r"\s+", " ", content).strip()
    if len(collapsed) <= max_chars:
        return collapsed
    return collapsed[: max_chars - 3].rstrip() + "..."


class HybridIndex:
    """SQLite FTS5 + sqlite-vec / BLOB cosine hybrid index."""

    def __init__(
        self,
        db_path: Path,
        embedding_provider: EmbeddingProvider | None = None,
    ) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.embedding_provider: EmbeddingProvider = embedding_provider or NullEmbeddingProvider()
        self._lock = threading.RLock()

        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA busy_timeout=10000;")
        self.conn.execute("PRAGMA foreign_keys=ON;")

        self.vec_backend = "blob-cosine"
        if self.embedding_provider.dim > 0 and self._try_load_sqlite_vec():
            self.vec_backend = "sqlite-vec"

        self._init_schema()

    def _try_load_sqlite_vec(self) -> bool:
        try:
            import sqlite_vec  # type: ignore

            self.conn.enable_load_extension(True)
            sqlite_vec.load(self.conn)
            self.conn.enable_load_extension(False)
            return True
        except Exception:
            try:
                self.conn.enable_load_extension(False)
            except Exception:
                pass
            return False

    def _init_schema(self) -> None:
        with self._lock, self.conn:
            self.conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    path TEXT UNIQUE NOT NULL,
                    namespace TEXT NOT NULL,
                    tier TEXT NOT NULL,
                    category TEXT NOT NULL,
                    status TEXT NOT NULL,
                    superseded_by TEXT,
                    title TEXT NOT NULL,
                    summary TEXT,
                    tags_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    archive_path TEXT,
                    content_sha256 TEXT NOT NULL,
                    is_inbox INTEGER NOT NULL DEFAULT 0
                );

                CREATE INDEX IF NOT EXISTS idx_documents_ns_status
                    ON documents(namespace, status, updated_at DESC);

                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
                    chunk_index INTEGER NOT NULL,
                    heading_path TEXT NOT NULL,
                    content TEXT NOT NULL,
                    chunk_sha256 TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id);

                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    chunk_id UNINDEXED,
                    doc_id UNINDEXED,
                    namespace UNINDEXED,
                    title,
                    tags,
                    heading_path,
                    content,
                    tokenize='porter unicode61'
                );

                CREATE TABLE IF NOT EXISTS embedding_cache (
                    chunk_sha256 TEXT NOT NULL,
                    model TEXT NOT NULL,
                    dim INTEGER NOT NULL,
                    vector BLOB NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (chunk_sha256, model, dim)
                );

                CREATE TABLE IF NOT EXISTS chunk_vectors (
                    chunk_id INTEGER PRIMARY KEY REFERENCES chunks(chunk_id) ON DELETE CASCADE,
                    namespace TEXT NOT NULL,
                    vector BLOB NOT NULL
                );
                """
            )
            if self.vec_backend == "sqlite-vec" and self.embedding_provider.dim > 0:
                dim = int(self.embedding_provider.dim)
                self.conn.execute(
                    f"""
                    CREATE VIRTUAL TABLE IF NOT EXISTS chunks_vec USING vec0(
                        chunk_id INTEGER PRIMARY KEY,
                        namespace TEXT partition key,
                        embedding float[{dim}]
                    );
                    """
                )
            self.conn.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES ('vec_backend', ?)",
                (self.vec_backend,),
            )

    def close(self) -> None:
        with self._lock:
            self.conn.close()

    def _delete_document_locked(self, doc_id: str) -> None:
        self.conn.execute("DELETE FROM chunks_fts WHERE doc_id = ?", (doc_id,))
        if self.vec_backend == "sqlite-vec":
            self.conn.execute(
                "DELETE FROM chunks_vec WHERE chunk_id IN (SELECT chunk_id FROM chunks WHERE doc_id = ?)",
                (doc_id,),
            )
        self.conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))

    def _extract_record(
        self,
        path: Path,
        repo_root: Path,
        archive_dir: Path | None,
    ) -> tuple[dict[str, Any], str, str] | None:
        rel = path.relative_to(repo_root).as_posix()
        parts = path.relative_to(repo_root).parts
        if not parts:
            return None

        raw_text = path.read_text(encoding="utf-8")
        try:
            meta, body = parse_frontmatter(raw_text)
        except FrontmatterError:
            return None

        is_inbox = parts[0] == "inbox"
        if is_inbox:
            doc_id = str(meta.get("id") or f"inb:{rel}")
            namespace = str(meta.get("namespace") or "shared")
            category = str(meta.get("suggested_category") or "journal")
            tier = "inbox"
            status = "active"
            title = str(meta.get("title") or path.stem)
            summary = _make_snippet(body, max_chars=240)
            tags = meta.get("tags") if isinstance(meta.get("tags"), list) else []
            created_at = str(meta.get("captured_at") or _utc_now_iso())
            updated_at = created_at
            superseded_by = None
            archive_path = None
            searchable_body = body
        else:
            if parts[0] not in NAMESPACES:
                return None
            doc_id = str(meta.get("id") or f"doc:{rel}")
            namespace = str(meta.get("namespace") or parts[0])
            category = str(meta.get("category") or (parts[1] if len(parts) > 1 else "journal"))
            tier = str(meta.get("tier") or ("hot" if category in HOT_CATEGORIES else "cold"))
            status = str(meta.get("status") or "active")
            title = str(meta.get("title") or path.stem)
            summary = str(meta.get("summary") or "")
            tags = meta.get("tags") if isinstance(meta.get("tags"), list) else []
            created_at = str(meta.get("created_at") or _utc_now_iso())
            updated_at = str(meta.get("updated_at") or created_at)
            superseded_by = meta.get("superseded_by")
            archive_path = meta.get("archive_path")
            searchable_body = body

            if status == "archived" and archive_path and archive_dir is not None:
                archived_file = archive_dir / str(archive_path)
                if archived_file.is_file():
                    archived_raw = archived_file.read_text(encoding="utf-8")
                    try:
                        _, archived_body = parse_frontmatter(archived_raw)
                        if archived_body.strip():
                            searchable_body = archived_body
                    except FrontmatterError:
                        searchable_body = archived_raw

        content_sha = hashlib.sha256(
            f"{raw_text}\n{searchable_body}\n{self.embedding_provider.model_name}:{self.embedding_provider.dim}".encode(
                "utf-8"
            )
        ).hexdigest()

        record = {
            "doc_id": doc_id,
            "path": rel,
            "namespace": namespace,
            "tier": tier,
            "category": category,
            "status": status,
            "superseded_by": str(superseded_by) if superseded_by else None,
            "title": title,
            "summary": summary,
            "tags": [str(t) for t in tags],
            "created_at": created_at,
            "updated_at": updated_at,
            "archive_path": str(archive_path) if archive_path else None,
            "content_sha256": content_sha,
            "is_inbox": 1 if is_inbox else 0,
        }
        return record, searchable_body, content_sha

    def _resolve_chunk_vectors(
        self,
        record: dict[str, Any],
        chunks: list[TextChunk],
    ) -> tuple[list[bytes], int, int]:
        if self.embedding_provider.dim <= 0 or not chunks:
            return [b"" for _ in chunks], 0, 0

        model = self.embedding_provider.model_name
        dim = self.embedding_provider.dim
        hashes = [c.chunk_sha256 for c in chunks]
        placeholders = ",".join("?" for _ in hashes)
        rows = self.conn.execute(
            f"""
            SELECT chunk_sha256, vector
            FROM embedding_cache
            WHERE model = ? AND dim = ? AND chunk_sha256 IN ({placeholders})
            """,
            [model, dim, *hashes],
        ).fetchall()
        cached = {row["chunk_sha256"]: bytes(row["vector"]) for row in rows}

        missing_indices: list[int] = []
        missing_texts: list[str] = []
        for idx, chunk in enumerate(chunks):
            if chunk.chunk_sha256 not in cached:
                missing_indices.append(idx)
                header = f"{record['title']}\n{chunk.heading_path}".strip()
                missing_texts.append(f"{header}\n\n{chunk.content}")

        reused = len(chunks) - len(missing_indices)
        computed = 0
        if missing_texts:
            vectors = self.embedding_provider.embed_documents(missing_texts)
            now = _utc_now_iso()
            for idx, vec in zip(missing_indices, vectors):
                if vec:
                    normed = l2_normalize(vec)
                    blob = pack_vector(normed)
                    chunk_hash = chunks[idx].chunk_sha256
                    cached[chunk_hash] = blob
                    self.conn.execute(
                        """
                        INSERT OR REPLACE INTO embedding_cache(chunk_sha256, model, dim, vector, updated_at)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (chunk_hash, model, dim, blob, now),
                    )
                    computed += 1

        blobs = [cached.get(c.chunk_sha256, b"") for c in chunks]
        return blobs, computed, reused

    def index_file(
        self,
        path: Path,
        repo_root: Path,
        archive_dir: Path | None = None,
        force: bool = False,
    ) -> tuple[bool, int, int]:
        """Index or update a single Markdown file. Returns (was_indexed, computed, reused)."""
        extracted = self._extract_record(path, repo_root, archive_dir)
        if extracted is None:
            return False, 0, 0
        record, searchable_body, content_sha = extracted

        with self._lock:
            existing = self.conn.execute(
                "SELECT doc_id, content_sha256 FROM documents WHERE path = ?",
                (record["path"],),
            ).fetchone()

            if existing and existing["content_sha256"] == content_sha and not force:
                return False, 0, 0

            chunks = chunk_markdown(searchable_body)
            if not chunks and record["summary"]:
                chunks = chunk_markdown(record["summary"])

            vector_blobs, computed, reused = self._resolve_chunk_vectors(record, chunks)

            with self.conn:
                # Remove any previous record matching either path or doc_id.
                if existing:
                    self._delete_document_locked(existing["doc_id"])
                prior_by_id = self.conn.execute(
                    "SELECT doc_id FROM documents WHERE doc_id = ?",
                    (record["doc_id"],),
                ).fetchone()
                if prior_by_id:
                    self._delete_document_locked(record["doc_id"])

                self.conn.execute(
                    """
                    INSERT INTO documents (
                        doc_id, path, namespace, tier, category, status, superseded_by,
                        title, summary, tags_json, created_at, updated_at, archive_path,
                        content_sha256, is_inbox
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        record["doc_id"],
                        record["path"],
                        record["namespace"],
                        record["tier"],
                        record["category"],
                        record["status"],
                        record["superseded_by"],
                        record["title"],
                        record["summary"],
                        json.dumps(record["tags"]),
                        record["created_at"],
                        record["updated_at"],
                        record["archive_path"],
                        record["content_sha256"],
                        record["is_inbox"],
                    ),
                )

                tags_text = " ".join(record["tags"])
                for chunk, vec_blob in zip(chunks, vector_blobs):
                    cur = self.conn.execute(
                        """
                        INSERT INTO chunks (doc_id, chunk_index, heading_path, content, chunk_sha256)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (
                            record["doc_id"],
                            chunk.chunk_index,
                            chunk.heading_path,
                            chunk.content,
                            chunk.chunk_sha256,
                        ),
                    )
                    chunk_id = int(cur.lastrowid)
                    self.conn.execute(
                        """
                        INSERT INTO chunks_fts (
                            chunk_id, doc_id, namespace, title, tags, heading_path, content
                        ) VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            chunk_id,
                            record["doc_id"],
                            record["namespace"],
                            record["title"],
                            tags_text,
                            chunk.heading_path,
                            chunk.content,
                        ),
                    )
                    if vec_blob:
                        self.conn.execute(
                            "INSERT INTO chunk_vectors (chunk_id, namespace, vector) VALUES (?, ?, ?)",
                            (chunk_id, record["namespace"], vec_blob),
                        )
                        if self.vec_backend == "sqlite-vec":
                            self.conn.execute(
                                "INSERT INTO chunks_vec (chunk_id, namespace, embedding) VALUES (?, ?, ?)",
                                (chunk_id, record["namespace"], vec_blob),
                            )

                self.conn.execute(
                    "INSERT OR REPLACE INTO meta(key, value) VALUES ('last_indexed_at', ?)",
                    (_utc_now_iso(),),
                )
        return True, computed, reused

    def index_repo(
        self,
        repo_root: Path,
        archive_dir: Path | None = None,
        force: bool = False,
    ) -> IndexStats:
        """Incrementally index all Markdown files under namespaces and inbox/."""
        repo_root = repo_root.resolve()
        md_files: list[Path] = []
        for ns in NAMESPACES:
            ns_dir = repo_root / ns
            if ns_dir.is_dir():
                md_files.extend(sorted(ns_dir.rglob("*.md")))
        inbox_dir = repo_root / "inbox"
        if inbox_dir.is_dir():
            md_files.extend(sorted(inbox_dir.rglob("*.md")))

        disk_paths = {p.relative_to(repo_root).as_posix() for p in md_files}
        indexed = 0
        skipped = 0
        total_computed = 0
        total_reused = 0

        for md_path in md_files:
            changed, computed, reused = self.index_file(
                md_path,
                repo_root=repo_root,
                archive_dir=archive_dir,
                force=force,
            )
            total_computed += computed
            total_reused += reused
            if changed:
                indexed += 1
            else:
                skipped += 1

        deleted = 0
        with self._lock, self.conn:
            existing_rows = self.conn.execute("SELECT doc_id, path FROM documents").fetchall()
            for row in existing_rows:
                if row["path"] not in disk_paths:
                    self._delete_document_locked(row["doc_id"])
                    deleted += 1
            self.conn.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES ('last_indexed_at', ?)",
                (_utc_now_iso(),),
            )

        return IndexStats(
            indexed=indexed,
            skipped=skipped,
            deleted=deleted,
            embeddings_computed=total_computed,
            embeddings_reused=total_reused,
            vec_backend=self.vec_backend,
        )

    def _fts_candidates(
        self,
        query: str,
        namespaces: tuple[str, ...],
        top_k: int = 30,
    ) -> list[int]:
        tokens = TOKEN_RE.findall(query)
        if not tokens:
            return []

        ns_placeholders = ",".join("?" for _ in namespaces)
        and_expr = " AND ".join(f'"{t}"' for t in tokens)
        rows = self.conn.execute(
            f"""
            SELECT chunk_id
            FROM chunks_fts
            WHERE chunks_fts MATCH ? AND namespace IN ({ns_placeholders})
            ORDER BY bm25(chunks_fts)
            LIMIT ?
            """,
            [and_expr, *namespaces, top_k],
        ).fetchall()
        chunk_ids = [int(r["chunk_id"]) for r in rows]

        if len(chunk_ids) < top_k and len(tokens) > 1:
            or_expr = " OR ".join(f'"{t}"' for t in tokens)
            or_rows = self.conn.execute(
                f"""
                SELECT chunk_id
                FROM chunks_fts
                WHERE chunks_fts MATCH ? AND namespace IN ({ns_placeholders})
                ORDER BY bm25(chunks_fts)
                LIMIT ?
                """,
                [or_expr, *namespaces, top_k],
            ).fetchall()
            seen = set(chunk_ids)
            for row in or_rows:
                cid = int(row["chunk_id"])
                if cid not in seen:
                    chunk_ids.append(cid)
                    seen.add(cid)
                    if len(chunk_ids) >= top_k:
                        break

        return chunk_ids

    def _vector_candidates(
        self,
        query: str,
        namespaces: tuple[str, ...],
        top_k: int = 30,
    ) -> list[int]:
        if self.embedding_provider.dim <= 0:
            return []
        q_vec = self.embedding_provider.embed_query(query)
        if not q_vec:
            return []
        q_vec = l2_normalize(q_vec)

        if self.vec_backend == "sqlite-vec":
            q_blob = pack_vector(q_vec)
            scored: list[tuple[float, int]] = []
            for ns in namespaces:
                rows = self.conn.execute(
                    """
                    SELECT chunk_id, distance
                    FROM chunks_vec
                    WHERE embedding MATCH ? AND namespace = ? AND k = ?
                    """,
                    (q_blob, ns, top_k),
                ).fetchall()
                for row in rows:
                    scored.append((float(row["distance"]), int(row["chunk_id"])))
            scored.sort(key=lambda item: item[0])
            return [cid for _, cid in scored[:top_k]]

        ns_placeholders = ",".join("?" for _ in namespaces)
        rows = self.conn.execute(
            f"SELECT chunk_id, vector FROM chunk_vectors WHERE namespace IN ({ns_placeholders})",
            list(namespaces),
        ).fetchall()
        scored_sim: list[tuple[float, int]] = []
        for row in rows:
            vec = unpack_vector(bytes(row["vector"]))
            sim = dot_product(q_vec, vec)
            scored_sim.append((sim, int(row["chunk_id"])))
        scored_sim.sort(key=lambda item: item[0], reverse=True)
        return [cid for _, cid in scored_sim[:top_k]]

    def search(
        self,
        query: str,
        namespaces: tuple[str, ...],
        categories: list[str] | None = None,
        tier: str = "all",
        date_from: str | None = None,
        date_to: str | None = None,
        include_historical: bool = False,
        limit: int = 8,
    ) -> list[SearchHit]:
        """Hybrid RRF search combining FTS5 BM25 and semantic vectors."""
        if not namespaces or not query.strip():
            return []
        limit = max(1, min(limit, 20))

        with self._lock:
            fts_ids = self._fts_candidates(query, namespaces, top_k=30)
            vec_ids = self._vector_candidates(query, namespaces, top_k=30)

            fts_ranks = {cid: rank for rank, cid in enumerate(fts_ids, start=1)}
            vec_ranks = {cid: rank for rank, cid in enumerate(vec_ids, start=1)}
            candidate_ids = list(dict.fromkeys([*fts_ids, *vec_ids]))
            if not candidate_ids:
                return []

            placeholders = ",".join("?" for _ in candidate_ids)
            rows = self.conn.execute(
                f"""
                SELECT
                    c.chunk_id,
                    c.heading_path,
                    c.content,
                    d.doc_id,
                    d.path,
                    d.title,
                    d.namespace,
                    d.tier,
                    d.category,
                    d.status,
                    d.updated_at,
                    d.is_inbox,
                    d.archive_path
                FROM chunks c
                JOIN documents d ON d.doc_id = c.doc_id
                WHERE c.chunk_id IN ({placeholders})
                """,
                candidate_ids,
            ).fetchall()

        now = dt.datetime.now(dt.timezone.utc)
        best_by_doc: dict[str, SearchHit] = {}

        for row in rows:
            if not include_historical and row["status"] == "superseded":
                continue
            if categories and row["category"] not in categories:
                continue
            if tier != "all" and row["tier"] != tier:
                continue
            updated_at = str(row["updated_at"])
            updated_date = updated_at[:10]
            if date_from and updated_date < date_from[:10]:
                continue
            if date_to and updated_date > date_to[:10]:
                continue

            cid = int(row["chunk_id"])
            rrf = 0.0
            if cid in fts_ranks:
                rrf += 1.0 / (60.0 + fts_ranks[cid])
            if cid in vec_ranks:
                rrf += 1.0 / (60.0 + vec_ranks[cid])

            if row["tier"] == "hot":
                rrf *= 1.10

            parsed_dt = _parse_iso_dt(updated_at)
            if parsed_dt is not None:
                age_days = max(0.0, (now - parsed_dt).total_seconds() / 86400.0)
                rrf *= 1.0 + 0.05 * math.exp(-age_days / 90.0)

            hit = SearchHit(
                doc_id=str(row["doc_id"]),
                path=str(row["path"]),
                title=str(row["title"]),
                namespace=str(row["namespace"]),
                tier=str(row["tier"]),
                category=str(row["category"]),
                status=str(row["status"]),
                updated_at=updated_at,
                heading_path=str(row["heading_path"]),
                snippet=_make_snippet(str(row["content"])),
                score=round(rrf, 6),
                is_inbox=bool(row["is_inbox"]),
                archive_path=row["archive_path"],
            )

            existing = best_by_doc.get(hit.doc_id)
            if existing is None or hit.score > existing.score:
                best_by_doc[hit.doc_id] = hit

        ranked = sorted(best_by_doc.values(), key=lambda h: h.score, reverse=True)
        return ranked[:limit]

    def get_doc_by_id_or_path(self, doc_id_or_path: str) -> dict[str, Any] | None:
        with self._lock:
            row = self.conn.execute(
                """
                SELECT doc_id, path, namespace, tier, category, status, superseded_by,
                       title, summary, tags_json, created_at, updated_at, archive_path, is_inbox
                FROM documents
                WHERE doc_id = ? OR path = ?
                LIMIT 1
                """,
                (doc_id_or_path, doc_id_or_path),
            ).fetchone()
        if not row:
            return None
        result = dict(row)
        result["tags"] = json.loads(result.pop("tags_json"))
        result["is_inbox"] = bool(result["is_inbox"])
        return result

    def list_docs(
        self,
        namespaces: tuple[str, ...],
        category: str | None = None,
        status: str = "active",
        tier: str | None = None,
    ) -> list[dict[str, Any]]:
        if not namespaces:
            return []
        ns_placeholders = ",".join("?" for _ in namespaces)
        clauses = [f"namespace IN ({ns_placeholders})", "status = ?"]
        params: list[Any] = [*namespaces, status]
        if category:
            clauses.append("category = ?")
            params.append(category)
        if tier:
            clauses.append("tier = ?")
            params.append(tier)

        where_sql = " AND ".join(clauses)
        with self._lock:
            rows = self.conn.execute(
                f"""
                SELECT doc_id, path, namespace, tier, category, status, title, summary,
                       tags_json, created_at, updated_at, archive_path, is_inbox
                FROM documents
                WHERE {where_sql}
                ORDER BY path ASC
                """,
                params,
            ).fetchall()
        docs: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["tags"] = json.loads(item.pop("tags_json"))
            item["is_inbox"] = bool(item["is_inbox"])
            docs.append(item)
        return docs

    def list_recent(
        self,
        namespaces: tuple[str, ...],
        days: int = 7,
        include_inbox: bool = True,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        if not namespaces:
            return []
        cutoff = (
            dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=max(0, days))
        ).strftime("%Y-%m-%dT%H:%M:%SZ")
        ns_placeholders = ",".join("?" for _ in namespaces)
        inbox_clause = "" if include_inbox else "AND is_inbox = 0"
        with self._lock:
            rows = self.conn.execute(
                f"""
                SELECT doc_id, path, namespace, tier, category, status, title, summary,
                       updated_at, is_inbox
                FROM documents
                WHERE namespace IN ({ns_placeholders})
                  AND updated_at >= ?
                  {inbox_clause}
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                [*namespaces, cutoff, max(1, min(limit, 100))],
            ).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["is_inbox"] = bool(item["is_inbox"])
            results.append(item)
        return results

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            meta_rows = self.conn.execute("SELECT key, value FROM meta").fetchall()
            counts = self.conn.execute(
                """
                SELECT
                    COUNT(*) AS total_docs,
                    SUM(CASE WHEN is_inbox = 1 THEN 1 ELSE 0 END) AS inbox_docs
                FROM documents
                """
            ).fetchone()
        meta_dict = {row["key"]: row["value"] for row in meta_rows}
        return {
            "db_path": str(self.db_path),
            "total_docs": int(counts["total_docs"] or 0),
            "inbox_docs": int(counts["inbox_docs"] or 0),
            "last_indexed_at": meta_dict.get("last_indexed_at"),
            "vec_backend": meta_dict.get("vec_backend", self.vec_backend),
            "embedding_model": self.embedding_provider.model_name,
            "embedding_dim": self.embedding_provider.dim,
        }
