"""Second-stage reranker: scores the hybrid's top candidates with features a first stage can't mix.

Features (all in [0, 1]):
  coverage  share of the query's content terms that appear in the chunk
  header    share of the query's content terms that appear in the title / section path
  dense     cosine similarity between query and chunk vectors
  bm25      BM25 score, divided by the best candidate's
The weights are fit on the dev split only (see evaluate.py), never on the test split.
It is a transparent, offline reranker; a cross-encoder can replace it behind the same interface.
"""
import math
from collections import Counter

import numpy as np

from .retrievers import BM25, Dense, chunk_text
from .text import terms

DEFAULT_WEIGHTS = {"coverage": 0.4, "header": 0.3, "dense": 0.2, "bm25": 0.1}


class Reranker:
    def __init__(self, chunks, bm25: BM25, dense: Dense, weights=None):
        self.chunks, self.bm25, self.dense = chunks, bm25, dense
        self.weights = dict(weights or DEFAULT_WEIGHTS)
        self._terms = [set(terms(chunk_text(c))) for c in chunks]
        self._header = [set(terms(c.header)) for c in chunks]
        df = Counter(t for ts in self._terms for t in ts)
        self._n = len(chunks)
        self.idf = {t: math.log((self._n + 1) / (f + 1)) + 1 for t, f in df.items()}

    def idf_coverage(self, query: str, i: int) -> float:
        """Coverage weighted by rarity; a term the corpus never uses gets the highest weight,
        so a question about something the docs don't cover scores low."""
        q = set(terms(query))
        unseen = math.log(self._n + 1) + 1
        total = sum(self.idf.get(t, unseen) for t in q)
        found = sum(self.idf.get(t, unseen) for t in q & self._terms[i])
        return found / total if total else 0.0

    def features(self, query: str, candidates: list[int]) -> list[dict]:
        q = set(terms(query))
        bm = self.bm25.scores(query)[candidates]
        bm_max = bm.max() if len(bm) and bm.max() > 0 else 1.0
        qv = self.dense.embed(query)
        out = []
        for j, i in enumerate(candidates):
            out.append({
                "coverage": len(q & self._terms[i]) / len(q) if q else 0.0,
                "header": len(q & self._header[i]) / len(q) if q else 0.0,
                "dense": max(float(self.dense.mat[i] @ qv), 0.0),
                "bm25": float(bm[j] / bm_max),
            })
        return out

    def rerank(self, query: str, candidates: list[int], k: int = 10):
        feats = self.features(query, candidates)
        scored = [(i, sum(self.weights[n] * f[n] for n in self.weights), f)
                  for i, f in zip(candidates, feats)]
        scored.sort(key=lambda x: -x[1])
        return scored[:k]


def weight_grid(step: float = 0.1):
    """All weightings of the four features that sum to 1, on a coarse grid."""
    ticks = np.round(np.arange(0, 1 + 1e-9, step), 2)
    for a in ticks:
        for b in ticks:
            for c in ticks:
                d = round(1 - a - b - c, 2)
                if d >= -1e-9:
                    yield {"coverage": float(a), "header": float(b), "dense": float(c), "bm25": max(d, 0.0)}
