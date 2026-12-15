"""Retrievers: BM25 (lexical), dense (word vectors), hybrid (reciprocal rank fusion).

The dense retriever runs fully offline on spaCy's Spanish word vectors (es_core_news_md):
IDF-weighted mean of word vectors with the common component removed (Arora et al., 2017, "SIF").
It is a deliberately small stand-in for a neural embedding model; `Retriever` is the seam where
one plugs in (any object with .search(query, k) -> list[(chunk_index, score)]).
"""
import math
import re
from collections import Counter
from functools import lru_cache

import numpy as np
from rank_bm25 import BM25Okapi

from .chunking import Chunk
from .text import terms

_RAW = re.compile(r"\w+", re.U)


def chunk_text(c: Chunk) -> str:
    """What gets indexed: the header (title + section) plus the body."""
    return f"{c.header}\n{c.text}"


class BM25:
    name = "bm25"

    def __init__(self, chunks: list[Chunk]):
        self.bm25 = BM25Okapi([terms(chunk_text(c)) or ["_"] for c in chunks])

    def scores(self, query: str) -> np.ndarray:
        return self.bm25.get_scores(terms(query))

    def search(self, query: str, k: int = 10):
        s = self.scores(query)
        top = np.argsort(-s)[:k]
        return [(int(i), float(s[i])) for i in top if s[i] > 0]


@lru_cache(maxsize=1)
def _vocab():
    import spacy
    return spacy.load("es_core_news_md", exclude=["tok2vec", "morphologizer", "parser", "senter",
                                                   "attribute_ruler", "lemmatizer", "ner"]).vocab


class Dense:
    name = "dense"

    def __init__(self, chunks: list[Chunk]):
        self.vocab = _vocab()
        docs = [self._tokens(chunk_text(c)) for c in chunks]
        df = Counter(w for d in docs for w in set(d))
        n = len(docs)
        self.idf = {w: math.log((n + 1) / (f + 1)) + 1 for w, f in df.items()}
        self.default_idf = math.log(n + 1) + 1
        raw = np.stack([self._embed_raw(d) for d in docs])
        # remove the first principal component, which mostly encodes "this is Spanish text"
        _, _, vt = np.linalg.svd(raw - raw.mean(0), full_matrices=False)
        self.pc = vt[0]
        self.mat = self._finish(raw)

    def _tokens(self, text: str) -> list[str]:
        return [w for w in _RAW.findall(text.lower()) if not w.isdigit()]

    def _embed_raw(self, toks: list[str]) -> np.ndarray:
        vecs, weights = [], []
        for w in toks:
            lex = self.vocab[w]
            if lex.has_vector and not lex.is_stop:
                vecs.append(lex.vector)
                weights.append(self.idf.get(w, self.default_idf) if hasattr(self, "idf") else 1.0)
        if not vecs:
            return np.zeros(self.vocab.vectors.shape[1], dtype=np.float32)
        return np.average(np.stack(vecs), axis=0, weights=weights)

    def _finish(self, m: np.ndarray) -> np.ndarray:
        m = np.atleast_2d(m)
        m = m - np.outer(m @ self.pc, self.pc)
        norms = np.linalg.norm(m, axis=1, keepdims=True)
        return m / np.where(norms == 0, 1, norms)

    def embed(self, text: str) -> np.ndarray:
        return self._finish(self._embed_raw(self._tokens(text)))[0]

    def scores(self, query: str) -> np.ndarray:
        return self.mat @ self.embed(query)

    def search(self, query: str, k: int = 10):
        s = self.scores(query)
        top = np.argsort(-s)[:k]
        return [(int(i), float(s[i])) for i in top]


class Hybrid:
    """Reciprocal rank fusion (Cormack et al., 2009): robust to the two retrievers' score scales."""
    name = "hybrid"

    def __init__(self, *retrievers, weights=None, k_rrf: int = 60, depth: int = 50):
        self.retrievers, self.k_rrf, self.depth = retrievers, k_rrf, depth
        self.weights = list(weights or [1.0] * len(retrievers))

    def search(self, query: str, k: int = 10):
        fused: dict[int, float] = {}
        for r, w in zip(self.retrievers, self.weights):
            for rank, (i, _) in enumerate(r.search(query, self.depth)):
                fused[i] = fused.get(i, 0.0) + w / (self.k_rrf + rank + 1)
        return sorted(fused.items(), key=lambda x: -x[1])[:k]
