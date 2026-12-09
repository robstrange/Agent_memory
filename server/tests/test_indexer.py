"""Unit tests for Markdown chunker and HybridIndex."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from agent_memory.chunker import chunk_markdown
from agent_memory.config import ALL_CATEGORIES, NAMESPACES
from agent_memory.embeddings import NullEmbeddingProvider, l2_normalize
from agent_memory.frontmatter import dump_frontmatter
from agent_memory.indexer import HybridIndex


class FakeEmbeddingProvider:
    """Deterministic 4-D semantic embedding provider for offline hybrid search tests."""

    model_name = "fake-embed-v1"
    dim = 4

    def __init__(self) -> None:
        self.doc_calls = 0
        self.query_calls = 0

    @staticmethod
    def _embed_text(text: str) -> list[float]:
        lowered = text.lower()
        # Axis 0: cloud/deployment/kubernetes, Axis 1: gardening/plants,
        # Axis 2: finance/budget, Axis 3: baseline
        v = [
            1.0 if any(w in lowered for w in ("kubernetes", "cluster", "container", "deploy")) else 0.0,
            1.0 if any(w in lowered for w in ("tomato", "garden", "soil", "pruning")) else 0.0,
            1.0 if any(w in lowered for w in ("invoice", "budget", "payroll")) else 0.0,
            0.1,
        ]
        return l2_normalize(v)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.doc_calls += len(texts)
        return [self._embed_text(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        self.query_calls += 1
        return self._embed_text(text)


def _setup_repo(root: Path) -> None:
    (root / "inbox").mkdir(parents=True, exist_ok=True)
    for ns in NAMESPACES:
        for cat in ALL_CATEGORIES:
            (root / ns / cat).mkdir(parents=True, exist_ok=True)


def _write_doc(
    root: Path,
    rel_path: str,
    doc_id: str,
    title: str,
    body: str,
    *,
    status: str = "active",
    superseded_by: str | None = None,
    updated_at: str = "2026-12-09T02:00:00Z",
) -> Path:
    parts = Path(rel_path).parts
    ns, cat = parts[0], parts[1]
    tier = "hot" if cat in ("guidance", "people", "projects", "decisions") else "cold"
    content = dump_frontmatter(
        {
            "id": doc_id,
            "title": title,
            "namespace": ns,
            "tier": tier,
            "category": cat,
            "status": status,
            "superseded_by": superseded_by,
            "tags": ["test"],
            "created_at": "2026-12-09T01:00:00Z",
            "updated_at": updated_at,
            "sources": ["seed"],
            "archive_path": None,
            "summary": f"Summary for {title}",
        },
        body,
    )
    target = root / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return target


class ChunkerAndIndexerTests(unittest.TestCase):
    def test_chunk_markdown_preserves_heading_hierarchy_and_splits_oversized(self) -> None:
        long_para = " ".join(["alpha"] * 90)
        body = (
            "# Architecture\n\nIntro paragraph.\n\n"
            "## Database\n\n" + long_para + "\n\n" + long_para + "\n\n"
            "### Locking\n\nUse flock on repo.lock.\n"
        )
        chunks = chunk_markdown(body, max_chars=500, overlap_chars=60)
        self.assertGreaterEqual(len(chunks), 4)
        self.assertEqual(chunks[0].heading_path, "# Architecture")
        self.assertTrue(any(c.heading_path == "# Architecture > ## Database" for c in chunks))
        self.assertEqual(chunks[-1].heading_path, "# Architecture > ## Database > ### Locking")
        # Deterministic hashes
        chunks_again = chunk_markdown(body, max_chars=500, overlap_chars=60)
        self.assertEqual([c.chunk_sha256 for c in chunks], [c.chunk_sha256 for c in chunks_again])

    def test_incremental_indexing_and_embedding_cache_reuse(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            _setup_repo(root)
            _write_doc(
                root,
                "work/projects/platform.md",
                "mem_plat",
                "Platform Rollout",
                "## Plan\n\nDeploy the Kubernetes cluster cleanly.\n",
            )
            doc2 = _write_doc(
                root,
                "personal/journal/2026-12-09.md",
                "mem_j1",
                "Garden Notes",
                "Planted tomato seedlings in raised beds.\n",
            )

            provider = FakeEmbeddingProvider()
            index = HybridIndex(Path(tmp) / "index.db", embedding_provider=provider)
            try:
                stats1 = index.index_repo(root)
                self.assertEqual(stats1.indexed, 2)
                self.assertEqual(stats1.skipped, 0)
                self.assertGreater(stats1.embeddings_computed, 0)
                first_doc_calls = provider.doc_calls

                # Second run with no changes skips everything and calls 0 embeddings.
                stats2 = index.index_repo(root)
                self.assertEqual(stats2.indexed, 0)
                self.assertEqual(stats2.skipped, 2)
                self.assertEqual(provider.doc_calls, first_doc_calls)

                # Forced re-index reuses cached embeddings with 0 new API calls.
                stats3 = index.index_repo(root, force=True)
                self.assertEqual(stats3.indexed, 2)
                self.assertEqual(stats3.embeddings_computed, 0)
                self.assertGreater(stats3.embeddings_reused, 0)
                self.assertEqual(provider.doc_calls, first_doc_calls)

                # Delete doc2 and confirm it is purged from index.
                doc2.unlink()
                stats4 = index.index_repo(root)
                self.assertEqual(stats4.deleted, 1)
                self.assertIsNone(index.get_doc_by_id_or_path("mem_j1"))
            finally:
                index.close()

    def test_hybrid_search_semantic_keyword_and_superseded_filtering(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            _setup_repo(root)
            _write_doc(
                root,
                "work/projects/k8s.md",
                "mem_k8s",
                "Container Infrastructure",
                "We run production workloads on a Kubernetes cluster.\n",
            )
            _write_doc(
                root,
                "work/decisions/old-db.md",
                "mem_old_db",
                "Old Database Choice",
                "Use Postgres for invoice ledger metadata.\n",
                status="superseded",
                superseded_by="mem_new_db",
            )
            _write_doc(
                root,
                "personal/journal/garden.md",
                "mem_garden",
                "Backyard",
                "Pruning tomato vines on Sunday.\n",
            )

            # Semantic-only query ("deploy") has no exact keyword in k8s.md,
            # but FakeEmbeddingProvider maps both "deploy" and "kubernetes" to axis 0.
            index = HybridIndex(Path(tmp) / "index.db", embedding_provider=FakeEmbeddingProvider())
            try:
                index.index_repo(root)
                hits = index.search("deploy!", namespaces=("work", "shared"))
                self.assertGreaterEqual(len(hits), 1)
                self.assertEqual(hits[0].doc_id, "mem_k8s")

                # Superseded docs excluded by default, included with include_historical=True.
                db_hits_default = index.search("Postgres", namespaces=("work",), include_historical=False)
                self.assertNotIn("mem_old_db", [h.doc_id for h in db_hits_default])
                db_hits_hist = index.search("Postgres", namespaces=("work",), include_historical=True)
                self.assertEqual(db_hits_hist[0].doc_id, "mem_old_db")
            finally:
                index.close()

    def test_fts5_only_fallback_with_null_embeddings_and_punctuation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            _setup_repo(root)
            _write_doc(
                root,
                "shared/guidance/rules.md",
                "mem_rules",
                "Tailscale Rules",
                "Always bind MCP locally and expose over tailscale serve.\n",
            )

            index = HybridIndex(Path(tmp) / "index.db", embedding_provider=NullEmbeddingProvider())
            try:
                index.index_repo(root)
                # Query includes FTS5 operators/punctuation that would break raw MATCH.
                hits = index.search('tailscale AND "serve"? (NOT broken)', namespaces=("shared",))
                self.assertEqual(len(hits), 1)
                self.assertEqual(hits[0].doc_id, "mem_rules")
            finally:
                index.close()


if __name__ == "__main__":
    unittest.main()
