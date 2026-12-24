"""Embedding protocol and local ONNX fastembed backend for obsidian-memory."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import numpy as np

from obsidian_memory.config import EMBEDDING_MODEL

if TYPE_CHECKING:
    from fastembed import TextEmbedding


class Embedder(Protocol):
    """Protocol for text embedding backends returning L2-normalized float32 arrays."""

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return an (N, D) L2-normalized float32 array for the given texts."""
        ...


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Return L2-normalized float32 2D vectors, guarding against zero-norm rows."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.size == 0:
        return arr.reshape(0, 0).astype(np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms == 0.0, 1.0, norms)
    return (arr / safe_norms).astype(np.float32, copy=False)


class FastEmbedder:
    """Lazy-loading local ONNX embedding wrapper backed by fastembed."""

    def __init__(self, cache_dir: Path, model_name: str = EMBEDDING_MODEL) -> None:
        self.cache_dir = Path(cache_dir)
        self.model_name = model_name
        self._model: TextEmbedding | None = None

    def _get_model(self) -> TextEmbedding:
        if self._model is None:
            # Avoid noisy Windows symlink warnings from huggingface_hub when Developer Mode is off.
            os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
            from fastembed import TextEmbedding

            self.cache_dir.mkdir(parents=True, exist_ok=True)
            self._model = TextEmbedding(
                model_name=self.model_name,
                cache_dir=str(self.cache_dir),
            )
        return self._model

    def embed(self, texts: list[str]) -> np.ndarray:
        """Compute L2-normalized float32 embeddings for a list of strings."""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        model = self._get_model()
        vectors = list(model.embed(texts))
        if not vectors:
            return np.empty((0, 0), dtype=np.float32)
        stacked = np.vstack(vectors).astype(np.float32, copy=False)
        return l2_normalize(stacked)

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        """Compute L2-normalized float32 embeddings optimized for stored passages."""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        model = self._get_model()
        fn = getattr(model, "passage_embed", model.embed)
        vectors = list(fn(texts))
        if not vectors:
            return np.empty((0, 0), dtype=np.float32)
        stacked = np.vstack(vectors).astype(np.float32, copy=False)
        return l2_normalize(stacked)

    def embed_query(self, query: str) -> np.ndarray:
        """Compute an L2-normalized float32 embedding optimized for a retrieval query."""
        if not query:
            return np.empty((0, 0), dtype=np.float32)

        model = self._get_model()
        fn = getattr(model, "query_embed", model.embed)
        vectors = list(fn([query]))
        if not vectors:
            return np.empty((0, 0), dtype=np.float32)
        stacked = np.vstack(vectors).astype(np.float32, copy=False)
        return l2_normalize(stacked)


def embed_passages(embedder: Embedder, texts: list[str]) -> np.ndarray:
    """Dispatch passage embedding to embedder.embed_passages if available, else embed."""
    fn = getattr(embedder, "embed_passages", None)
    if callable(fn):
        return fn(texts)
    return embedder.embed(texts)


def embed_query(embedder: Embedder, query: str) -> np.ndarray:
    """Dispatch query embedding to embedder.embed_query if available, else embed."""
    fn = getattr(embedder, "embed_query", None)
    if callable(fn):
        return fn(query)
    return embedder.embed([query])
