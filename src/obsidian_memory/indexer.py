"""Hybrid RAG indexer combining SQLite FTS5, local embeddings, RRF, and Vault Index."""

from __future__ import annotations

import contextlib
import hashlib
import re
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from obsidian_memory.chunker import Chunk, NoteMeta, chunk_markdown
from obsidian_memory.config import Settings
from obsidian_memory.embeddings import Embedder, FastEmbedder, embed_passages, embed_query
from obsidian_memory.locking import file_lock, vault_lock_path
from obsidian_memory.redactor import redact_text
from obsidian_memory.vault import (
    VaultAccessError,
    atomic_write_text,
    iter_allowed_markdown_files,
    render_frontmatter,
    resolve_vault_path,
)

_CONTROL_FILES = frozenset({"memory/vault index.md", "memory/review queue.md"})
_FTS_TOKEN_RE = re.compile(r"[\w.:-]+", re.UNICODE)
_RRF_K = 60
_CANONICAL_BOOST = 1.15
_CANDIDATE_POOL = 20
_MAX_HIT_CHARS = 1800
_MIN_VECTOR_SIM = 0.05
_INDEX_SCHEMA_VERSION = "2"
_CANONICAL_NOTE_TYPES = frozenset({"canonical", "core_profile", "reference"})

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS index_meta (
    key TEXT PRIMARY KEY,
    value TEXT
);

CREATE TABLE IF NOT EXISTS files (
    rel_path TEXT PRIMARY KEY,
    mtime_ns INTEGER,
    sha256 TEXT,
    note_type TEXT,
    domain TEXT,
    status TEXT,
    summary TEXT,
    tags TEXT DEFAULT '',
    updated TEXT
);

CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    rel_path TEXT,
    chunk_index INTEGER,
    heading TEXT,
    domain TEXT,
    note_type TEXT,
    status TEXT,
    updated TEXT,
    text TEXT,
    embedding BLOB
);

CREATE INDEX IF NOT EXISTS idx_chunks_rel_path ON chunks(rel_path);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    heading,
    text,
    content='chunks',
    content_rowid='id'
);

CREATE TABLE IF NOT EXISTS redaction_alerts (
    rel_path TEXT,
    kind TEXT,
    PRIMARY KEY (rel_path, kind)
);
"""


@dataclass(frozen=True, slots=True)
class SearchHit:
    """A single ranked hybrid search result chunk."""

    rel_path: str
    heading: str
    domain: str
    note_type: str
    updated: str
    score: float
    text: str


@dataclass(frozen=True, slots=True)
class IndexStats:
    """Summary counts produced by a VaultIndexer.sync() run."""

    indexed_files: int
    skipped_files: int
    deleted_files: int
    total_chunks: int
    redaction_alerts: int


def _sanitize_fts_query(query: str) -> str | None:
    """Convert raw user text into a safe Unicode-aware FTS5 OR query without syntax errors."""
    tokens = _FTS_TOKEN_RE.findall(query)
    if not tokens:
        return None
    return " OR ".join(f'"{token}"' for token in tokens)


def _format_review_alert(today_str: str, rel_path: str, kind: str, line_number: int) -> str:
    """Format a Review Queue checklist line for a detected secret."""
    return (
        f"- [ ] **Secret Redacted** ({today_str}) — `{rel_path}`: "
        f"{kind} detected (line {line_number}). Move secret to `Restricted/` or scrub it."
    )


def _enrich_chunks_with_tags(meta: NoteMeta, chunks: list[Chunk]) -> list[Chunk]:
    """Ensure frontmatter tags (and frontmatter-only notes) are searchable via FTS5 + vectors."""
    non_empty = [c for c in chunks if c.text.strip()]
    if not non_empty:
        if meta.tags or meta.summary:
            parts = [f"[{meta.title}]"]
            if meta.summary:
                parts.append(meta.summary)
            if meta.tags:
                parts.append("Tags: " + ", ".join(meta.tags))
            return [
                Chunk(
                    rel_path=meta.rel_path,
                    heading="Overview",
                    chunk_index=0,
                    text="\n".join(parts),
                    meta=meta,
                )
            ]
        return []

    if meta.tags:
        tag_line = "Tags: " + ", ".join(meta.tags)
        first = non_empty[0]
        if tag_line.lower() not in first.text.lower():
            non_empty[0] = Chunk(
                rel_path=first.rel_path,
                heading=first.heading,
                chunk_index=first.chunk_index,
                text=f"{first.text}\n{tag_line}",
                meta=first.meta,
            )
    return non_empty


class VaultIndexer:
    """SQLite FTS5 + vector hybrid indexer and Vault Index maintainer."""

    def __init__(
        self,
        settings: Settings,
        embedder: Embedder | None = None,
        *,
        min_vector_similarity: float = _MIN_VECTOR_SIM,
    ) -> None:
        self.settings = settings
        self.embedder: Embedder = (
            embedder
            if embedder is not None
            else FastEmbedder(
                cache_dir=settings.model_cache_dir,
                model_name=settings.embedding_model,
            )
        )
        self.min_vector_similarity = min_vector_similarity
        self._schema_ready_path: Path | None = None

    def _require_vault_root(self) -> Path:
        if self.settings.vault_root is None:
            raise VaultAccessError(
                "Obsidian vault path is not configured. "
                "Set OBSIDIAN_VAULT_PATH or run scripts/setup.py."
            )
        return self.settings.vault_root

    def _connect(self) -> sqlite3.Connection:
        self.settings.db_path.parent.mkdir(parents=True, exist_ok=True)
        existed = self.settings.db_path.exists()
        conn = sqlite3.connect(self.settings.db_path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 15000;")
        if self._schema_ready_path != self.settings.db_path or not existed:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.executescript(_SCHEMA_SQL)
            # Migrate older index.db files lacking files.tags.
            cols = {row["name"] for row in conn.execute("PRAGMA table_info(files)")}
            if "tags" not in cols:
                conn.execute("ALTER TABLE files ADD COLUMN tags TEXT DEFAULT ''")
            self._schema_ready_path = self.settings.db_path
        return conn

    def _read_index_meta(self, conn: sqlite3.Connection) -> dict[str, str]:
        return {
            str(row["key"]): str(row["value"])
            for row in conn.execute("SELECT key, value FROM index_meta")
        }

    def _write_index_meta(self, conn: sqlite3.Connection, updates: dict[str, str]) -> None:
        for key, value in updates.items():
            conn.execute(
                "INSERT OR REPLACE INTO index_meta (key, value) VALUES (?, ?)",
                (key, value),
            )

    def _delete_chunk_rows(self, conn: sqlite3.Connection, rel_path: str) -> None:
        rows = conn.execute(
            "SELECT id, heading, text FROM chunks WHERE rel_path = ?",
            (rel_path,),
        ).fetchall()
        for row in rows:
            conn.execute(
                "INSERT INTO chunks_fts(chunks_fts, rowid, heading, text) VALUES ('delete', ?, ?, ?)",
                (row["id"], row["heading"], row["text"]),
            )
        conn.execute("DELETE FROM chunks WHERE rel_path = ?", (rel_path,))

    def _delete_file_rows(self, conn: sqlite3.Connection, rel_path: str) -> None:
        self._delete_chunk_rows(conn, rel_path)
        conn.execute("DELETE FROM files WHERE rel_path = ?", (rel_path,))
        conn.execute("DELETE FROM redaction_alerts WHERE rel_path = ?", (rel_path,))

    def _insert_file_and_chunks(
        self,
        conn: sqlite3.Connection,
        rel_path: str,
        mtime_ns: int,
        sha256: str,
        meta: NoteMeta,
        chunks: list[Chunk],
        embeddings: np.ndarray,
        current_alert_kinds: set[str],
        new_alert_kinds: list[str],
    ) -> None:
        self._delete_chunk_rows(conn, rel_path)
        conn.execute(
            """
            INSERT OR REPLACE INTO files (
                rel_path, mtime_ns, sha256, note_type, domain, status, summary, tags, updated
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                rel_path,
                mtime_ns,
                sha256,
                meta.note_type,
                meta.domain,
                meta.status,
                meta.summary,
                ",".join(meta.tags),
                meta.updated,
            ),
        )
        for idx, chunk in enumerate(chunks):
            blob = embeddings[idx].astype(np.float32, copy=False).tobytes()
            cursor = conn.execute(
                """
                INSERT INTO chunks (
                    rel_path, chunk_index, heading, domain, note_type, status, updated, text, embedding
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    chunk.rel_path,
                    chunk.chunk_index,
                    chunk.heading,
                    meta.domain,
                    meta.note_type,
                    meta.status,
                    meta.updated,
                    chunk.text,
                    blob,
                ),
            )
            conn.execute(
                "INSERT INTO chunks_fts(rowid, heading, text) VALUES (?, ?, ?)",
                (cursor.lastrowid, chunk.heading, chunk.text),
            )
        if not current_alert_kinds:
            conn.execute("DELETE FROM redaction_alerts WHERE rel_path = ?", (rel_path,))
        else:
            placeholders = ", ".join("?" for _ in current_alert_kinds)
            conn.execute(
                f"DELETE FROM redaction_alerts WHERE rel_path = ? AND kind NOT IN ({placeholders})",  # noqa: S608
                [rel_path, *sorted(current_alert_kinds)],
            )
        for kind in new_alert_kinds:
            conn.execute(
                "INSERT OR IGNORE INTO redaction_alerts (rel_path, kind) VALUES (?, ?)",
                (rel_path, kind),
            )

    def _append_review_queue_alerts(self, alert_lines: list[str], today_str: str) -> None:
        vault_root = self._require_vault_root()
        queue_path = resolve_vault_path(vault_root, "Memory/Review Queue.md")
        joined_lines = "\n".join(alert_lines) + "\n"
        lock_file = vault_lock_path(vault_root, self.settings.data_dir)
        with file_lock(lock_file):
            if queue_path.exists():
                existing = queue_path.read_text(encoding="utf-8", errors="replace")
                if existing.strip():
                    prefix = existing if existing.endswith("\n") else (existing + "\n")
                    atomic_write_text(queue_path, prefix + joined_lines)
                    return

            header = render_frontmatter(
                {
                    "type": "review_queue",
                    "domain": "memory",
                    "status": "active",
                    "updated": datetime.now(UTC).date(),
                },
                "\n# Review Queue\n\n",
            )
            atomic_write_text(queue_path, header + joined_lines)

    def sync(
        self,
        full: bool = False,
        update_vault_index: bool = True,
        *,
        best_effort_alerts: bool = False,
    ) -> IndexStats:
        """Synchronize allowed vault markdown notes into SQLite FTS5 + vector storage."""
        vault_root = self._require_vault_root()
        resolved_root = vault_root.resolve()
        allowed_files = iter_allowed_markdown_files(vault_root)
        today_str = datetime.now(UTC).date().isoformat()

        indexed_files = 0
        skipped_files = 0
        deleted_files = 0
        redaction_alerts = 0
        pending_alert_lines: list[str] = []
        seen_paths: set[str] = set()

        with contextlib.closing(self._connect()) as conn:
            index_meta = self._read_index_meta(conn)
            effective_full = full
            if (
                index_meta.get("schema_version") != _INDEX_SCHEMA_VERSION
                or index_meta.get("embedding_model") != self.settings.embedding_model
            ):
                effective_full = True

            existing_files: dict[str, tuple[int, str]] = {
                row["rel_path"]: (int(row["mtime_ns"]), str(row["sha256"]))
                for row in conn.execute("SELECT rel_path, mtime_ns, sha256 FROM files")
            }
            seen_alerts: set[tuple[str, str]] = {
                (row["rel_path"], row["kind"])
                for row in conn.execute("SELECT rel_path, kind FROM redaction_alerts")
            }
            embedding_dim: int | None = None

            for file_path in allowed_files:
                rel_path = file_path.relative_to(resolved_root).as_posix()
                if rel_path.lower() in _CONTROL_FILES:
                    continue

                try:
                    stat = file_path.stat()
                except (FileNotFoundError, PermissionError):
                    continue

                mtime_ns = stat.st_mtime_ns
                prev = existing_files.get(rel_path)

                if not effective_full and prev is not None and prev[0] == mtime_ns:
                    seen_paths.add(rel_path)
                    skipped_files += 1
                    continue

                try:
                    raw = file_path.read_text(encoding="utf-8", errors="replace")
                except (FileNotFoundError, PermissionError):
                    continue

                seen_paths.add(rel_path)
                sha256 = hashlib.sha256(raw.encode("utf-8")).hexdigest()

                if not effective_full and prev is not None and prev[1] == sha256:
                    with conn:
                        conn.execute(
                            "UPDATE files SET mtime_ns = ? WHERE rel_path = ?",
                            (mtime_ns, rel_path),
                        )
                    skipped_files += 1
                    continue

                redacted_raw, findings = redact_text(raw)
                current_alert_kinds = {finding.kind for finding in findings}
                stale_keys = {
                    key
                    for key in seen_alerts
                    if key[0] == rel_path and key[1] not in current_alert_kinds
                }
                seen_alerts -= stale_keys

                new_alert_kinds: list[str] = []
                for finding in findings:
                    alert_key = (rel_path, finding.kind)
                    if alert_key not in seen_alerts:
                        seen_alerts.add(alert_key)
                        new_alert_kinds.append(finding.kind)
                        pending_alert_lines.append(
                            _format_review_alert(
                                today_str, rel_path, finding.kind, finding.line_number
                            )
                        )
                        redaction_alerts += 1

                mtime_iso = datetime.fromtimestamp(
                    stat.st_mtime, tz=UTC
                ).date().isoformat()
                meta, raw_chunks = chunk_markdown(rel_path, redacted_raw, mtime_iso=mtime_iso)
                non_empty_chunks = _enrich_chunks_with_tags(meta, raw_chunks)
                if non_empty_chunks:
                    embeddings = embed_passages(
                        self.embedder, [c.text for c in non_empty_chunks]
                    )
                    if embeddings.ndim == 2 and embeddings.shape[1] > 0:
                        embedding_dim = int(embeddings.shape[1])
                else:
                    embeddings = np.empty((0, 0), dtype=np.float32)

                with conn:
                    self._insert_file_and_chunks(
                        conn=conn,
                        rel_path=rel_path,
                        mtime_ns=mtime_ns,
                        sha256=sha256,
                        meta=meta,
                        chunks=non_empty_chunks,
                        embeddings=embeddings,
                        current_alert_kinds=current_alert_kinds,
                        new_alert_kinds=new_alert_kinds,
                    )
                indexed_files += 1

            removed_paths = sorted(set(existing_files) - seen_paths)
            if removed_paths:
                with conn:
                    for old_path in removed_paths:
                        self._delete_file_rows(conn, old_path)
                deleted_files = len(removed_paths)

            meta_updates = {
                "schema_version": _INDEX_SCHEMA_VERSION,
                "embedding_model": self.settings.embedding_model,
            }
            if embedding_dim is not None:
                meta_updates["embedding_dim"] = str(embedding_dim)
            with conn:
                self._write_index_meta(conn, meta_updates)

            total_chunks = int(
                conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            )

        if pending_alert_lines:
            try:
                self._append_review_queue_alerts(pending_alert_lines, today_str)
            except OSError:
                if not best_effort_alerts:
                    raise

        if update_vault_index:
            self.regenerate_vault_index()

        return IndexStats(
            indexed_files=indexed_files,
            skipped_files=skipped_files,
            deleted_files=deleted_files,
            total_chunks=total_chunks,
            redaction_alerts=redaction_alerts,
        )

    def regenerate_vault_index(self) -> Path:
        """Rebuild Memory/Vault Index.md from active canonical notes in SQLite."""
        vault_root = self._require_vault_root()
        with contextlib.closing(self._connect()) as conn:
            canonical_rows = conn.execute(
                """
                SELECT rel_path, domain, summary, updated
                FROM files
                WHERE LOWER(note_type) = 'canonical' AND LOWER(status) = 'active'
                ORDER BY LOWER(domain) ASC, rel_path ASC
                """
            ).fetchall()
            ref_rows = conn.execute(
                """
                SELECT rel_path, domain, updated
                FROM files
                WHERE LOWER(note_type) = 'reference' AND LOWER(status) = 'active'
                ORDER BY LOWER(domain) ASC, rel_path ASC
                """
            ).fetchall()

        today = datetime.now(UTC).date()
        lines: list[str] = ["# Vault Index", ""]

        domain_entries: dict[str, list[str]] = {}
        domain_order: list[str] = []

        def _ensure_domain(dom: str) -> list[str]:
            normalized = dom.strip().lower() or "general"
            if normalized not in domain_entries:
                domain_entries[normalized] = []
                domain_order.append(normalized)
            return domain_entries[normalized]

        for row in canonical_rows:
            domain = str(row["domain"])
            raw_summary = " ".join(str(row["summary"]).splitlines()).strip()
            summary = raw_summary or Path(str(row["rel_path"])).stem
            _ensure_domain(domain).append(
                f"- `{row['rel_path']}` — {summary} *(updated {row['updated']})*"
            )

        ref_groups: dict[tuple[str, str], list[str]] = {}
        for row in ref_rows:
            domain = str(row["domain"]).strip().lower() or "general"
            parent = Path(str(row["rel_path"])).parent.as_posix()
            folder_label = "./" if parent in ("", ".") else f"{parent}/"
            ref_groups.setdefault((domain, folder_label), []).append(str(row["updated"]))

        for (domain, folder_label), updated_list in sorted(
            ref_groups.items(), key=lambda item: (item[0][0].lower(), item[0][1])
        ):
            count = len(updated_list)
            noun = "reference note" if count == 1 else "reference notes"
            max_updated = max(updated_list) if updated_list else today.isoformat()
            _ensure_domain(domain).append(
                f"- `{folder_label}` — {count} {noun} (search via `memory_search`) *(updated {max_updated})*"
            )

        if not domain_order:
            lines.append("_No active canonical notes indexed yet._")
        else:
            domain_order.sort(key=str.lower)
            for idx, domain in enumerate(domain_order):
                if idx > 0:
                    lines.append("")
                lines.append(f"## {domain}")
                lines.extend(domain_entries[domain])

        body = "\n".join(lines) + "\n"
        content = render_frontmatter(
            {
                "type": "vault_index",
                "domain": "memory",
                "status": "active",
                "updated": today,
            },
            body,
        )
        index_path = resolve_vault_path(vault_root, "Memory/Vault Index.md")
        atomic_write_text(index_path, content)
        return index_path

    def search(
        self,
        query: str,
        domain: str | None = None,
        limit: int = 5,
        include_archived: bool = False,
        auto_sync: bool = True,
        min_vector_similarity: float | None = None,
    ) -> list[SearchHit]:
        """Run hybrid FTS5 BM25 + cosine vector search fused with Reciprocal Rank Fusion."""
        if limit <= 0:
            return []

        if auto_sync:
            self.sync(full=False, update_vault_index=False, best_effort_alerts=True)

        if not query or not query.strip():
            return []

        candidate_pool = max(_CANDIDATE_POOL, limit * 4)
        sim_floor = (
            self.min_vector_similarity
            if min_vector_similarity is None
            else min_vector_similarity
        )

        clauses: list[str] = []
        params: list[str] = []
        if not include_archived:
            clauses.append("LOWER(c.status) NOT IN ('archived', 'superseded')")
            clauses.append("LOWER(c.note_type) != 'archive'")
        if domain is not None and domain.strip():
            clauses.append("LOWER(c.domain) = LOWER(?)")
            params.append(domain.strip())
        where_sql = (" AND " + " AND ".join(clauses)) if clauses else ""

        with contextlib.closing(self._connect()) as conn:
            # Phase 1: fetch only lightweight (id, embedding) rows for vector scoring.
            vec_rows = conn.execute(
                f"SELECT c.id, c.embedding FROM chunks c WHERE 1 = 1 {where_sql}",  # noqa: S608
                params,
            ).fetchall()

            if not vec_rows:
                return []

            bm25_ranks: dict[int, int] = {}
            fts_query = _sanitize_fts_query(query)
            if fts_query:
                bm25_rows = conn.execute(
                    f"""
                    SELECT c.id
                    FROM chunks_fts
                    JOIN chunks c ON c.id = chunks_fts.rowid
                    WHERE chunks_fts MATCH ? {where_sql}
                    ORDER BY bm25(chunks_fts) ASC
                    LIMIT ?
                    """,  # noqa: S608
                    [fts_query, *params, candidate_pool],
                ).fetchall()
                for rank, row in enumerate(bm25_rows, start=1):
                    bm25_ranks[int(row["id"])] = rank

            vec_ranks: dict[int, int] = {}
            query_mat = embed_query(self.embedder, query)
            if query_mat.size > 0:
                q_vec = query_mat[0].astype(np.float32, copy=False)
                valid_vecs: list[tuple[int, np.ndarray]] = []
                for row in vec_rows:
                    blob = row["embedding"]
                    if not blob:
                        continue
                    vec = np.frombuffer(blob, dtype=np.float32)
                    if vec.shape == q_vec.shape:
                        valid_vecs.append((int(row["id"]), vec))

                if valid_vecs:
                    matrix = np.vstack([vec for _, vec in valid_vecs]).astype(
                        np.float32, copy=False
                    )
                    sims = matrix @ q_vec
                    top_indices = np.argsort(-sims, kind="stable")[:candidate_pool]
                    rank = 1
                    for idx in top_indices:
                        if float(sims[int(idx)]) < sim_floor:
                            continue
                        chunk_id = valid_vecs[int(idx)][0]
                        vec_ranks[chunk_id] = rank
                        rank += 1

            candidate_ids = sorted(set(bm25_ranks) | set(vec_ranks))
            if not candidate_ids:
                return []

            # Phase 2: fetch full text & metadata only for matched candidate IDs.
            placeholders = ", ".join("?" for _ in candidate_ids)
            detail_rows = conn.execute(
                f"""
                SELECT c.id, c.rel_path, c.chunk_index, c.heading, c.domain,
                       c.note_type, c.updated, c.text
                FROM chunks c
                WHERE c.id IN ({placeholders})
                """,  # noqa: S608
                candidate_ids,
            ).fetchall()

        chunk_by_id = {int(row["id"]): row for row in detail_rows}
        scored: list[tuple[float, str, int, sqlite3.Row]] = []
        for chunk_id in candidate_ids:
            row = chunk_by_id.get(chunk_id)
            if row is None:
                continue
            score = 0.0
            if chunk_id in bm25_ranks:
                score += 1.0 / (_RRF_K + bm25_ranks[chunk_id])
            if chunk_id in vec_ranks:
                score += 1.0 / (_RRF_K + vec_ranks[chunk_id])
            if str(row["note_type"]).lower() in _CANONICAL_NOTE_TYPES:
                score *= _CANONICAL_BOOST
            scored.append((score, str(row["rel_path"]), int(row["chunk_index"]), row))

        scored.sort(key=lambda item: (-item[0], item[1], item[2]))
        return [
            SearchHit(
                rel_path=str(row["rel_path"]),
                heading=str(row["heading"]),
                domain=str(row["domain"]),
                note_type=str(row["note_type"]),
                updated=str(row["updated"]),
                score=score,
                text=str(row["text"])[:_MAX_HIT_CHARS],
            )
            for score, _, _, row in scored[:limit]
        ]
