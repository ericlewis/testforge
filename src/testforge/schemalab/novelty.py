"""Vectorized Embedding-Space Schema Novelty Gate (stops template collapse at 100k+ scale)."""

from __future__ import annotations

import hashlib
import re
from typing import Callable, Sequence

import numpy as np

from testforge.core.types import DecisionQuestion, compute_schema_fingerprint

_WORD_RE = re.compile(r"[a-z0-9]+")


def hashed_bow_embed(text: str, dim: int = 256) -> np.ndarray:
    """Zero-dependency L2-normalized word+bigram projection (swap in UltraBERT-Embed-150M in prod)."""
    vec = np.zeros(dim, dtype=np.float32)
    toks = _WORD_RE.findall(text.lower())
    feats = list(toks) + [f"{toks[i]}_{toks[i+1]}" for i in range(len(toks) - 1)]
    for feat in feats:
        h = int(hashlib.blake2b(feat.encode("utf-8"), digest_size=8).hexdigest(), 16)
        idx = h % dim
        sign = 1.0 if ((h >> 63) & 1) == 0 else -1.0
        vec[idx] += sign
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-12 else vec


class SchemaNoveltyGate:
    """
    Rejects candidate schemas whose cosine similarity to existing registered schemas
    meets or exceeds `max_cosine`.

    Uses a contiguous growable NumPy matrix for vectorized BLAS dot-product checks.
    Pass `embed_fn=lambda s: embed_model.encode(s, normalize_embeddings=True)`
    (e.g., `dmis-lab/UltraBERT-Embed-150M`) in production.
    """

    def __init__(
        self,
        max_cosine: float = 0.85,
        embed_fn: Callable[[str], Sequence[float] | np.ndarray] | None = None,
    ):
        self.max_cosine = float(max_cosine)
        self.embed_fn = embed_fn or hashed_bow_embed
        self._fingerprints: set[str] = set()
        self._mat: np.ndarray | None = None
        self._count: int = 0

    @property
    def size(self) -> int:
        return self._count

    @staticmethod
    def schema_text(questions: Sequence[DecisionQuestion]) -> str:
        parts = []
        for q in questions:
            opts = " | ".join(f"{o.label}: {o.description}" for o in q.options)
            parts.append(f"[{q.kind}] {q.prompt} -> {opts}")
        return " || ".join(parts)

    @staticmethod
    def _l2_norm(v: Sequence[float] | np.ndarray) -> np.ndarray:
        arr = np.asarray(v, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(arr))
        return arr / norm if norm > 1e-12 else np.zeros_like(arr)

    def _append_vec(self, vec: np.ndarray) -> None:
        dim = vec.shape[0]
        if self._mat is None:
            self._mat = np.zeros((64, dim), dtype=np.float32)
        elif self._count >= self._mat.shape[0]:
            grown = np.zeros((self._mat.shape[0] * 2, dim), dtype=np.float32)
            grown[: self._count] = self._mat[: self._count]
            self._mat = grown
        self._mat[self._count] = vec
        self._count += 1

    def check_and_register(self, questions: Sequence[DecisionQuestion]) -> tuple[bool, float]:
        fp = compute_schema_fingerprint(questions)
        if fp in self._fingerprints:
            return False, 1.0

        vec = self._l2_norm(self.embed_fn(self.schema_text(questions)))
        max_sim = 0.0
        if self._mat is not None and self._count > 0:
            sims = self._mat[: self._count] @ vec
            max_sim = float(np.max(sims))

        if max_sim >= self.max_cosine:
            return False, max_sim

        self._fingerprints.add(fp)
        self._append_vec(vec)
        return True, max_sim
