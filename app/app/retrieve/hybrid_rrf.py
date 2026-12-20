from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi


@dataclass
class RetrievedChunk:
    score: float
    repo: str
    commit_sha: str
    path: str
    language: str
    symbol_name: str
    start_line: int
    end_line: int
    content: str

    @property
    def citation(self) -> str:
        return f"{self.repo}@{self.commit_sha[:7]}:{self.path}#L{self.start_line}-L{self.end_line}"


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[A-Za-z_][A-Za-z0-9_]*|\d+", text.lower())


def _hash_embedding(text: str, dim: int = 384) -> np.ndarray:
    """Lightweight deterministic embedding (no external model download needed in CI)."""
    vec = np.zeros(dim, dtype=np.float32)
    tokens = _tokenize(text)
    if not tokens:
        return vec
    for tok in tokens:
        idx = hash(tok) % dim
        sign = -1.0 if (hash(tok + "_s") & 1) else 1.0
        vec[idx] += sign
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec /= norm
    return vec


class HybridRRFIndex:
    def __init__(self, chunks: list[dict[str, Any]], dim: int = 384) -> None:
        self.chunks = chunks
        self.dim = dim

        corpus_tokens = [
            _tokenize(
                f"{c.get('path', '')} {c.get('symbol_name', '')} {c.get('language', '')} {c.get('content', '')}"
            )
            for c in chunks
        ]
        self.bm25 = BM25Okapi(corpus_tokens) if corpus_tokens else None

        if chunks:
            mats = [
                _hash_embedding(
                    f"{c.get('path', '')} {c.get('symbol_name', '')} {c.get('content', '')[:1200]}",
                    dim=dim,
                )
                for c in chunks
            ]
            self.dense_matrix = np.vstack(mats)
        else:
            self.dense_matrix = np.zeros((0, dim), dtype=np.float32)

    @classmethod
    def from_jsonl(cls, jsonl_path: str | Path, dim: int = 384) -> "HybridRRFIndex":
        path = Path(jsonl_path)
        chunks: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    chunks.append(json.loads(line))
        return cls(chunks=chunks, dim=dim)

    def search(self, query: str, top_k: int = 5, rrf_k: int = 60) -> list[RetrievedChunk]:
        n = len(self.chunks)
        if n == 0:
            return []

        # 1. BM25 ranking
        bm25_ranks: dict[int, int] = {}
        if self.bm25 is not None:
            scores = self.bm25.get_scores(_tokenize(query))
            order = np.argsort(-scores)
            for rank, idx in enumerate(order, start=1):
                bm25_ranks[int(idx)] = rank

        # 2. Dense ranking
        q_vec = _hash_embedding(query, dim=self.dim)
        sims = self.dense_matrix @ q_vec
        dense_order = np.argsort(-sims)
        dense_ranks = {int(idx): rank for rank, idx in enumerate(dense_order, start=1)}

        # 3. Reciprocal Rank Fusion (RRF)
        rrf_scores: dict[int, float] = {}
        for idx in range(n):
            r_bm25 = bm25_ranks.get(idx, n + 1)
            r_dense = dense_ranks.get(idx, n + 1)
            score = (1.0 / (rrf_k + r_bm25)) + (1.0 / (rrf_k + r_dense))
            if not math.isfinite(score):
                score = 0.0
            rrf_scores[idx] = score

        ranked = sorted(rrf_scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]

        results: list[RetrievedChunk] = []
        for idx, score in ranked:
            c = self.chunks[idx]
            results.append(
                RetrievedChunk(
                    score=round(score, 6),
                    repo=c.get("repo", ""),
                    commit_sha=c.get("commit_sha", ""),
                    path=c.get("path", ""),
                    language=c.get("language", ""),
                    symbol_name=c.get("symbol_name", ""),
                    start_line=int(c.get("start_line", 1)),
                    end_line=int(c.get("end_line", 1)),
                    content=c.get("content", ""),
                )
            )
        return results


if __name__ == "__main__":
    idx = HybridRRFIndex.from_jsonl("data/chunks.jsonl")
    hits = idx.search("verify signature timestamp", top_k=3)
    for h in hits:
        print(f"{h.score:.4f} | {h.citation} | {h.symbol_name}")
