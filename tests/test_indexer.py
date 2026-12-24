"""Tests for FastEmbedder, VaultIndexer, hybrid search, redaction alerts, and Vault Index."""

from __future__ import annotations

import contextlib
import hashlib
import os
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from obsidian_memory.config import DEFAULT_DATA_DIR, EMBEDDING_MODEL, Settings
from obsidian_memory.embeddings import Embedder, FastEmbedder
from obsidian_memory.indexer import IndexStats, SearchHit, VaultIndexer

_CONCEPT_BUCKETS: dict[str, int] = {
    "router": 0,
    "gateway": 0,
    "ingress": 0,
    "firewall": 0,
    "subnet": 0,
    "build": 1,
    "runner": 1,
    "proxy": 1,
    "cache": 1,
    "pipeline": 1,
    "garden": 2,
    "irrigation": 2,
    "sprinkler": 2,
    "valve": 2,
    "lawn": 2,
}


class FakeEmbedder:
    """Deterministic unit-norm float32 embedder with concept buckets for tests."""

    dims = 64

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dims), dtype=np.float32)

        rows = np.zeros((len(texts), self.dims), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            tokens = re.findall(r"[a-z0-9]+", text.lower())
            for token in tokens:
                bucket = _CONCEPT_BUCKETS.get(token)
                if bucket is not None:
                    rows[row_idx, bucket] += 4.0
                else:
                    digest = hashlib.sha256(token.encode("utf-8")).digest()
                    idx = 3 + (int.from_bytes(digest[:4], "big") % (self.dims - 3))
                    rows[row_idx, idx] += 1.0
            norm = float(np.linalg.norm(rows[row_idx]))
            if norm > 0.0:
                rows[row_idx] /= norm
            else:
                rows[row_idx, 0] = 1.0
        return rows.astype(np.float32)


def _make_settings(tmp_path: Path, model_cache_dir: Path | None = None) -> Settings:
    vault_root = tmp_path / "vault"
    vault_root.mkdir(parents=True, exist_ok=True)
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    return Settings(
        vault_root=vault_root,
        data_dir=data_dir,
        db_path=data_dir / "index.db",
        state_path=data_dir / "state.json",
        model_cache_dir=model_cache_dir or (data_dir / "models"),
    )


def _write_note(vault_root: Path, rel_path: str, content: str) -> Path:
    path = vault_root / rel_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


class TestVaultIndexer:
    def test_incremental_sync_skips_unchanged_and_handles_direct_obsidian_edits(
        self, tmp_path: Path
    ) -> None:
        settings = _make_settings(tmp_path)
        assert settings.vault_root is not None
        _write_note(
            settings.vault_root,
            "Engineering/Gateway.md",
            "---\ndomain: engineering\nsummary: Main gateway setup\n---\n# Gateway\n\nPrimary ingress.\n",
        )
        sprinkler = _write_note(
            settings.vault_root,
            "Personal/Garden.md",
            "---\ndomain: personal\nsummary: Yard irrigation\n---\n# Garden\n\nSpring startup.\n",
        )
        # Excluded folder should never be indexed
        _write_note(
            settings.vault_root,
            "Restricted/Secrets.md",
            "# Restricted\n\nDo not index.\n",
        )

        embedder: Embedder = FakeEmbedder()
        indexer = VaultIndexer(settings=settings, embedder=embedder)

        first = indexer.sync()
        assert isinstance(first, IndexStats)
        assert first.indexed_files == 2
        assert first.skipped_files == 0
        assert first.deleted_files == 0
        assert first.total_chunks == 2
        assert first.redaction_alerts == 0

        # Second sync with no file changes should skip all files
        second = indexer.sync()
        assert second.indexed_files == 0
        assert second.skipped_files == 2
        assert second.deleted_files == 0
        assert second.total_chunks == 2

        # Direct Obsidian edit on one note and deletion of another
        _write_note(
            settings.vault_root,
            "Engineering/Gateway.md",
            "---\ndomain: engineering\nsummary: Updated gateway setup\n---\n# Gateway\n\nPort 8443 forwarded.\n",
        )
        sprinkler.unlink()

        third = indexer.sync()
        assert third.indexed_files == 1
        assert third.skipped_files == 0
        assert third.deleted_files == 1
        assert third.total_chunks == 1

        # auto_sync=True in search picks up unsynced direct edits immediately
        _write_note(
            settings.vault_root,
            "Personal/Planter.md",
            "# Planter\n\nDrip irrigation zone 4.\n",
        )
        hits = indexer.search("irrigation", auto_sync=True)
        assert any(h.rel_path == "Personal/Planter.md" for h in hits)

        # full=True re-indexes every allowed file
        full_stats = indexer.sync(full=True)
        assert full_stats.indexed_files == 2
        assert full_stats.skipped_files == 0

        # Confirm DB uses WAL mode, sits outside vault, and excludes Vault Index / Review Queue chunks
        assert settings.db_path.exists()
        assert not (settings.vault_root / "index.db").exists()
        with contextlib.closing(sqlite3.connect(settings.db_path)) as conn:
            journal_mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
            assert journal_mode.lower() == "wal"
            indexed_paths = {
                row[0] for row in conn.execute("SELECT DISTINCT rel_path FROM chunks").fetchall()
            }
            assert "Memory/Vault Index.md" not in indexed_paths
            assert "Memory/Review Queue.md" not in indexed_paths

    def test_hybrid_search_handles_fts_special_chars_and_semantic_matches(
        self, tmp_path: Path
    ) -> None:
        settings = _make_settings(tmp_path)
        assert settings.vault_root is not None
        _write_note(
            settings.vault_root,
            "Engineering/BuildRunner.md",
            (
                "---\ndomain: engineering\n---\n"
                "# BuildRunner\n\n"
                "## Cache Proxy\n"
                "Service runs via Runner-4 at 192.0.2.35:8443 behind foo/bar route.\n"
            ),
        )
        _write_note(
            settings.vault_root,
            "Engineering/Networking.md",
            (
                "---\ndomain: engineering\n---\n"
                "# Networking\n\n"
                "## Core\n"
                "Edge ingress acts as the main gateway with firewall subnet isolation.\n"
            ),
        )
        _write_note(
            settings.vault_root,
            "Personal/Irrigation.md",
            (
                "---\ndomain: personal\n---\n"
                "# Irrigation\n\n"
                "## Valves\n"
                "Shut off main lawn valve before winterizing.\n"
            ),
        )

        indexer = VaultIndexer(settings=settings, embedder=FakeEmbedder())
        indexer.sync()

        for special_query in ['192.0.2.35:8443', 'Runner-4 "unmatched', 'foo/bar', 'AND OR NOT ///']:
            hits = indexer.search(special_query, auto_sync=False)
            assert isinstance(hits, list)
            if special_query != "AND OR NOT ///":
                assert len(hits) >= 1
                assert hits[0].rel_path == "Engineering/BuildRunner.md"
                assert isinstance(hits[0], SearchHit)

        # Semantic-only query: "router" does not appear verbatim in Networking.md
        semantic_hits = indexer.search("router", auto_sync=False)
        assert len(semantic_hits) >= 1
        assert semantic_hits[0].rel_path == "Engineering/Networking.md"

        # Domain filter restricts results
        personal_hits = indexer.search("gateway", domain="personal", auto_sync=False)
        assert all(h.domain == "personal" for h in personal_hits)

        # Wide single table row exceeding 1,800 chars is truncated at 1,800 chars in hits
        wide_cell = "payload-" + ("x" * 1900)
        _write_note(
            settings.vault_root,
            "Engineering/WideTable.md",
            f"---\ndomain: engineering\n---\n# WideTable\n\n| Col |\n| --- |\n| {wide_cell} |\n",
        )
        wide_hits = indexer.search("payload", auto_sync=True)
        assert wide_hits[0].rel_path == "Engineering/WideTable.md"
        assert len(wide_hits[0].text) == 1800

    def test_canonical_boost_and_archived_exclusion(self, tmp_path: Path) -> None:
        settings = _make_settings(tmp_path)
        assert settings.vault_root is not None
        shared_body = (
            "## Firewall Policy\n"
            "Gateway firewall drops unsolicited packets across every subnet.\n"
        )
        _write_note(
            settings.vault_root,
            "Engineering/Firewall.md",
            f"---\ndomain: engineering\nstatus: active\n---\n# Firewall\n\n{shared_body}",
        )
        _write_note(
            settings.vault_root,
            "Memory/Staging/Firewall Draft.md",
            f"---\ndomain: engineering\nstatus: active\n---\n# Firewall Draft\n\n{shared_body}",
        )
        _write_note(
            settings.vault_root,
            "Memory/Archive/Old Firewall.md",
            f"---\ndomain: engineering\n---\n# Old Firewall\n\n{shared_body}",
        )
        _write_note(
            settings.vault_root,
            "Engineering/Superseded Firewall.md",
            f"---\ndomain: engineering\nstatus: superseded\n---\n# Superseded Firewall\n\n{shared_body}",
        )

        indexer = VaultIndexer(settings=settings, embedder=FakeEmbedder())
        indexer.sync()

        active_hits = indexer.search("firewall subnet gateway", limit=10, include_archived=False)
        active_paths = [h.rel_path for h in active_hits]
        assert "Memory/Archive/Old Firewall.md" not in active_paths
        assert "Engineering/Superseded Firewall.md" not in active_paths
        assert active_paths[0] == "Engineering/Firewall.md"
        assert "Memory/Staging/Firewall Draft.md" in active_paths
        assert active_hits[0].score > active_hits[1].score

        all_hits = indexer.search("firewall subnet gateway", limit=10, include_archived=True)
        all_paths = [h.rel_path for h in all_hits]
        assert "Memory/Archive/Old Firewall.md" in all_paths
        assert "Engineering/Superseded Firewall.md" in all_paths

    def test_indexing_redacts_secret_and_deduplicates_review_queue_alert(
        self, tmp_path: Path
    ) -> None:
        settings = _make_settings(tmp_path)
        assert settings.vault_root is not None
        raw_secret = "sk-live-super-secret-value-987654321"
        raw_bearer = "tok_live_bearer_alpha_1234567890"
        _write_note(
            settings.vault_root,
            "Engineering/Credentials.md",
            (
                "---\ndomain: engineering\n---\n"
                "# Credentials\n\n"
                f'api_key = "{raw_secret}"\n'
                f"Authorization: Bearer {raw_bearer}\n"
            ),
        )

        indexer = VaultIndexer(settings=settings, embedder=FakeEmbedder())
        first = indexer.sync()
        assert first.redaction_alerts == 2

        with contextlib.closing(sqlite3.connect(settings.db_path)) as conn:
            chunk_texts = [
                row[0] for row in conn.execute("SELECT text FROM chunks").fetchall()
            ]
        joined = "\n".join(chunk_texts)
        assert raw_secret not in joined
        assert raw_bearer not in joined
        assert "[REDACTED:secret_assignment]" in joined
        assert "[REDACTED:bearer_token]" in joined

        review_queue_path = settings.vault_root / "Memory" / "Review Queue.md"
        assert review_queue_path.exists()
        queue_text_1 = review_queue_path.read_text(encoding="utf-8")
        today_str = datetime.now(timezone.utc).date().isoformat()
        assert f"**Secret Redacted** ({today_str})" in queue_text_1
        assert "`Engineering/Credentials.md`" in queue_text_1
        assert "secret_assignment detected (line 6)" in queue_text_1
        assert "bearer_token detected (line 7)" in queue_text_1

        # Re-sync (even full=True or editing an unrelated line) must not duplicate alerts
        _write_note(
            settings.vault_root,
            "Engineering/Credentials.md",
            (
                "---\ndomain: engineering\n---\n"
                "# Credentials\n\n"
                f'api_key = "{raw_secret}"\n'
                f"Authorization: Bearer {raw_bearer}\n"
                "Extra harmless note line.\n"
            ),
        )
        second = indexer.sync()
        assert second.redaction_alerts == 0
        third = indexer.sync(full=True)
        assert third.redaction_alerts == 0

        queue_text_2 = review_queue_path.read_text(encoding="utf-8")
        assert queue_text_2 == queue_text_1

        # Scrubbing the secret clears redaction_alerts so a future re-introduction alerts again
        _write_note(
            settings.vault_root,
            "Engineering/Credentials.md",
            "---\ndomain: engineering\n---\n# Credentials\n\nAll secrets moved to Restricted/.\n",
        )
        cleaned = indexer.sync()
        assert cleaned.redaction_alerts == 0
        with contextlib.closing(sqlite3.connect(settings.db_path)) as conn:
            remaining = conn.execute(
                "SELECT COUNT(*) FROM redaction_alerts WHERE rel_path = ?",
                ("Engineering/Credentials.md",),
            ).fetchone()[0]
            assert remaining == 0

        _write_note(
            settings.vault_root,
            "Engineering/Credentials.md",
            "---\ndomain: engineering\n---\n# Credentials\n\nOPENAI_API_KEY=sk-proj-newsecretvalue1234567890\n",
        )
        reintroduced = indexer.sync()
        assert reintroduced.redaction_alerts == 1


    def test_vault_index_regenerated_with_active_canonical_notes_only(
        self, tmp_path: Path
    ) -> None:
        settings = _make_settings(tmp_path)
        assert settings.vault_root is not None
        _write_note(
            settings.vault_root,
            "Engineering/Kubernetes.md",
            (
                "---\n"
                "domain: engineering\n"
                "status: active\n"
                "summary: Staging Kubernetes cluster.\n"
                "updated: 2026-05-10\n"
                "---\n# Kubernetes\n\nCluster nodes.\n"
            ),
        )
        _write_note(
            settings.vault_root,
            "Personal/Irrigation.md",
            (
                "---\n"
                "domain: personal\n"
                "status: active\n"
                "summary: Backyard sprinkler schedule.\n"
                "updated: 2026-05-11\n"
                "---\n# Irrigation\n\nZones 1-4.\n"
            ),
        )
        _write_note(
            settings.vault_root,
            "Engineering/OldGateway.md",
            "---\ndomain: engineering\nstatus: superseded\nsummary: Old gateway.\n---\n# Old\n\nLegacy.\n",
        )
        _write_note(
            settings.vault_root,
            "Memory/Core Profile.md",
            "---\nstatus: active\n---\n# Core Profile\n\nUser preferences.\n",
        )
        _write_note(
            settings.vault_root,
            "Memory/Staging/Candidate.md",
            "---\ndomain: engineering\nstatus: active\n---\n# Candidate\n\nStaging note.\n",
        )
        _write_note(
            settings.vault_root,
            "Memory/Archive/Retired.md",
            "---\ndomain: engineering\n---\n# Retired\n\nArchived note.\n",
        )

        indexer = VaultIndexer(settings=settings, embedder=FakeEmbedder())
        indexer.sync(update_vault_index=True)

        index_path = settings.vault_root / "Memory" / "Vault Index.md"
        assert index_path.exists()
        content = index_path.read_text(encoding="utf-8")

        assert "type: vault_index" in content
        assert "domain: memory" in content
        assert "status: active" in content
        assert f"updated: {datetime.now(timezone.utc).date().isoformat()}" in content

        assert "`Engineering/Kubernetes.md` — Staging Kubernetes cluster. *(updated 2026-05-10)*" in content
        assert "`Personal/Irrigation.md` — Backyard sprinkler schedule. *(updated 2026-05-11)*" in content
        assert content.index("Engineering/Kubernetes.md") < content.index("Personal/Irrigation.md")

        for excluded in (
            "OldGateway.md",
            "Core Profile.md",
            "Candidate.md",
            "Retired.md",
            "Vault Index.md",
            "Review Queue.md",
        ):
            assert excluded not in content

    def test_reference_notes_get_canonical_boost_and_folder_rollup(
        self, tmp_path: Path
    ) -> None:
        settings = _make_settings(tmp_path)
        assert settings.vault_root is not None
        shared_body = "## Integration Details\nTelemetry exporter local API configuration.\n"
        _write_note(
            settings.vault_root,
            "Engineering/Services/Integrations/Telemetry.md",
            (
                "---\n"
                "type: reference\n"
                "domain: engineering\n"
                "status: active\n"
                "summary: Telemetry exporter config.\n"
                "updated: 2026-12-05\n"
                "---\n# Telemetry\n\n" + shared_body
            ),
        )
        _write_note(
            settings.vault_root,
            "Engineering/Services/Integrations/Metrics.md",
            (
                "---\n"
                "type: reference\n"
                "domain: engineering\n"
                "status: active\n"
                "summary: Metrics collector endpoints.\n"
                "updated: 2026-12-04\n"
                "---\n# Metrics\n\n## Details\nLocal metrics scraper.\n"
            ),
        )
        _write_note(
            settings.vault_root,
            "Memory/Staging/Telemetry Draft.md",
            f"---\ndomain: engineering\nstatus: active\n---\n# Draft\n\n{shared_body}",
        )

        indexer = VaultIndexer(settings=settings, embedder=FakeEmbedder())
        indexer.sync(update_vault_index=True)

        # Reference note gets canonical 1.15x boost over identical staging note
        hits = indexer.search("Telemetry exporter local API", limit=5, auto_sync=False)
        assert hits[0].rel_path == "Engineering/Services/Integrations/Telemetry.md"
        assert hits[0].score > hits[1].score

        # Vault Index rolls up reference folder into a single summary line
        index_text = (settings.vault_root / "Memory" / "Vault Index.md").read_text(
            encoding="utf-8"
        )
        assert "Telemetry.md" not in index_text
        assert "Metrics.md" not in index_text
        assert (
            "`Engineering/Services/Integrations/` — 2 reference notes "
            "(search via `memory_search`) *(updated 2026-12-05)*"
        ) in index_text

    def test_sync_skips_file_vanished_mid_walk(self, tmp_path: Path) -> None:
        from unittest.mock import patch

        settings = _make_settings(tmp_path)
        assert settings.vault_root is not None
        keep = _write_note(settings.vault_root, "Engineering/Keep.md", "# Keep\n\nStable note.\n")
        vanished = settings.vault_root / "Engineering" / "Vanished.md"

        with patch(
            "obsidian_memory.indexer.iter_allowed_markdown_files",
            return_value=[keep.resolve(), vanished],
        ):
            indexer = VaultIndexer(settings=settings, embedder=FakeEmbedder())
            stats = indexer.sync(update_vault_index=False)

        assert stats.indexed_files == 1
        assert stats.total_chunks == 1

    def test_unicode_fts_tags_indexing_similarity_floor_and_model_reindex(
        self, tmp_path: Path
    ) -> None:
        settings = _make_settings(tmp_path)
        assert settings.vault_root is not None
        _write_note(
            settings.vault_root,
            "Engineering/Munich.md",
            (
                "---\n"
                "domain: Engineering\n"
                "tags:\n"
                "  - kubernetes\n"
                "  - edge-proxy\n"
                "---\n"
                "# Café München\n\n"
                "Notes on résumé parsing and 日本語メモ support.\n"
            ),
        )
        _write_note(
            settings.vault_root,
            "Engineering/StubTagged.md",
            "---\ndomain: engineering\ntags: [canary-rollout]\nsummary: Canary rollout checklist.\n---\n",
        )

        indexer = VaultIndexer(settings=settings, embedder=FakeEmbedder())
        indexer.sync(update_vault_index=True)

        # 1. Unicode FTS5 matching
        assert any(
            h.rel_path == "Engineering/Munich.md"
            for h in indexer.search("München café", auto_sync=False)
        )
        assert any(
            h.rel_path == "Engineering/Munich.md"
            for h in indexer.search("日本語メモ", auto_sync=False)
        )

        # 2. Frontmatter tags and frontmatter-only stub notes are searchable
        assert any(
            h.rel_path == "Engineering/Munich.md"
            for h in indexer.search("kubernetes", auto_sync=False)
        )
        assert any(
            h.rel_path == "Engineering/StubTagged.md"
            for h in indexer.search("canary-rollout", auto_sync=False)
        )

        # 3. Case-insensitive domain coalescing in Vault Index.md (no duplicate headings)
        vault_index = (settings.vault_root / "Memory" / "Vault Index.md").read_text(encoding="utf-8")
        assert vault_index.lower().count("## engineering") == 1

        # 4. Similarity floor suppresses orthogonal noise when BM25 misses
        class ZeroVectorEmbedder:
            def embed(self, texts: list[str]) -> np.ndarray:
                arr = np.zeros((len(texts), 8), dtype=np.float32)
                for idx, txt in enumerate(texts):
                    arr[idx, 0 if "query" not in txt else 1] = 1.0
                return arr

        noisy_indexer = VaultIndexer(
            settings=settings, embedder=ZeroVectorEmbedder(), min_vector_similarity=0.2
        )
        noisy_indexer.sync(full=True, update_vault_index=False)
        assert noisy_indexer.search("zzquery_completely_unrelated", auto_sync=False) == []

        # 5. Changing embedding_model in settings auto-triggers full reindex
        switched_settings = Settings(
            vault_root=settings.vault_root,
            data_dir=settings.data_dir,
            db_path=settings.db_path,
            state_path=settings.state_path,
            model_cache_dir=settings.model_cache_dir,
            embedding_model="custom/model-v2",
        )
        switched_indexer = VaultIndexer(settings=switched_settings, embedder=FakeEmbedder())
        rebuild_stats = switched_indexer.sync(full=False, update_vault_index=False)
        assert rebuild_stats.indexed_files == 2
        assert rebuild_stats.skipped_files == 0




class TestFastEmbedderSmoke:
    def test_real_fastembed_smoke(self, tmp_path: Path) -> None:
        cache_env = os.environ.get("OBSIDIAN_MEMORY_TEST_MODEL_CACHE")
        model_cache = Path(cache_env).expanduser() if cache_env else (DEFAULT_DATA_DIR / "models")
        settings = _make_settings(tmp_path, model_cache_dir=model_cache)
        assert settings.vault_root is not None

        embedder = FastEmbedder(cache_dir=settings.model_cache_dir, model_name=EMBEDDING_MODEL)
        assert embedder._model is None

        _write_note(
            settings.vault_root,
            "Engineering/TunnelProxy.md",
            (
                "---\ndomain: engineering\n---\n"
                "# Reverse Tunnel Proxy\n\n"
                "Edge relay forwards remote multiplayer and SSH connections into the private network.\n"
            ),
        )
        _write_note(
            settings.vault_root,
            "Personal/Garden.md",
            (
                "---\ndomain: personal\n---\n"
                "# Lawn Sprinkler\n\n"
                "Automated timer waters front yard grass every Tuesday and Friday morning.\n"
            ),
        )

        indexer = VaultIndexer(settings=settings, embedder=embedder)
        stats = indexer.sync()
        assert stats.indexed_files == 2
        assert embedder._model is not None

        probe = embedder.embed(["hello world"])
        assert probe.dtype == np.float32
        assert probe.ndim == 2 and probe.shape[0] == 1
        assert np.isclose(np.linalg.norm(probe[0]), 1.0, atol=1e-4)

        hits = indexer.search("remote network proxy relay", limit=2, auto_sync=False)
        assert len(hits) == 2
        assert hits[0].rel_path == "Engineering/TunnelProxy.md"
