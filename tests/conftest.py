"""Shared test fixtures and deterministic helpers for obsidian-memory tests."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np

from obsidian_memory.config import Settings

CONCEPT_BUCKETS: dict[str, int] = {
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
                bucket = CONCEPT_BUCKETS.get(token)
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


def make_settings(
    tmp_path: Path,
    *,
    create_vault: bool = True,
    model_cache_dir: Path | None = None,
) -> Settings:
    """Build isolated Settings rooted under tmp_path."""
    vault_root = tmp_path / "vault"
    if create_vault:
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


def write_note(vault_root: Path, rel_path: str, content: str) -> Path:
    """Write a UTF-8 Markdown note under vault_root, creating parent directories."""
    path = vault_root / rel_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path
