"""The RAG pipeline: retrieve -> (rerank) -> decide to answer or abstain -> generate -> check.

Every call returns a trace: what each stage saw, scored and decided, with timings, so a wrong
answer can be traced to the stage that caused it.
"""
import json
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path

from . import generate, grounding
from .chunking import STRATEGIES, load_docs
from .rerank import Reranker
from .retrievers import BM25, Dense, Hybrid

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "data" / "corpus"
RETRIEVERS = ("dense", "bm25", "hybrid", "hybrid+rerank")


@dataclass
class Config:
    chunking: str = "heading"
    retriever: str = "hybrid+rerank"
    k: int = 5                      # chunks returned
    candidates: int = 30            # first-stage depth fed to the reranker
    context: int = 3                # chunks given to the generator
    abstain_below: float = 0.5      # answer only if the best chunk covers this share of the query
    generator: str = "extractive"   # or "llm"

    @property
    def name(self) -> str:
        return f"{self.retriever}/{self.chunking}"


class Index:
    """Chunks plus every retriever built over them, shared by configs with the same chunking."""

    def __init__(self, chunking: str = "heading", corpus: Path = CORPUS):
        self.chunks = STRATEGIES[chunking](load_docs(corpus))
        self.bm25 = BM25(self.chunks)
        self.dense = Dense(self.chunks)
        self.hybrid = Hybrid(self.bm25, self.dense)
        self.reranker = Reranker(self.chunks, self.bm25, self.dense)


class RAG:
    def __init__(self, config: Config | None = None, index: Index | None = None):
        self.config = config or Config()
        self.index = index or Index(self.config.chunking)

    def retrieve(self, query: str):
        c, ix = self.config, self.index
        t = time.perf_counter()
        if c.retriever == "hybrid+rerank":
            first = ix.hybrid.search(query, c.candidates)
            ranked = ix.reranker.rerank(query, [i for i, _ in first], c.k)
            hits = [(i, s) for i, s, _ in ranked]
            stage = {"first_stage": [[ix.chunks[i].id, round(s, 4)] for i, s in first[:10]],
                     "rerank_features": {ix.chunks[i].id: {k: round(v, 3) for k, v in f.items()}
                                         for i, _, f in ranked}}
        else:
            hits = {"dense": ix.dense, "bm25": ix.bm25, "hybrid": ix.hybrid}[c.retriever].search(query, c.k)
            stage = {}
        stage["ms"] = round((time.perf_counter() - t) * 1000, 2)
        return hits, stage

    def confidence(self, query: str, hits) -> float:
        """Rarity-weighted share of the question's terms found in the best of the top 3 chunks."""
        if not hits:
            return 0.0
        return max(self.index.reranker.idf_coverage(query, i) for i, _ in hits[:3])

    def ask(self, question: str, trace_path: Path | None = None) -> dict:
        c, ix = self.config, self.index
        t0 = time.perf_counter()
        hits, stage = self.retrieve(question)
        conf = self.confidence(question, hits)
        used = [ix.chunks[i] for i, _ in hits[: c.context]]
        sources = [f"{ch.header}\n{ch.text}" for ch in used]
        t = time.perf_counter()
        if conf < c.abstain_below:
            answer, abstained = generate.ABSTAIN, True
        elif c.generator == "llm":
            answer = generate.llm(question, sources)
            abstained = answer.strip() == generate.ABSTAIN
        else:
            answer, abstained = generate.extractive(question, [ch.text for ch in used], ix.dense), False
        gen_ms = round((time.perf_counter() - t) * 1000, 2)
        check = grounding.check(answer, sources) if not abstained else {"verdict": "abstained"}
        if c.generator == "llm" and check.get("verdict") == "fail":
            answer = generate.ABSTAIN + " (la respuesta generada no pasó el chequeo de fuentes)"
            abstained = True
        result = {
            "id": uuid.uuid4().hex[:12],
            "question": question,
            "config": asdict(c),
            "answer": answer,
            "abstained": abstained,
            "confidence": round(conf, 3),
            "citations": [{"n": n, "doc": ch.doc, "section": ch.header, "chunk": ch.id}
                          for n, ch in enumerate(used, start=1)],
            "retrieval": {"hits": [[ix.chunks[i].id, round(s, 4)] for i, s in hits], **stage},
            "grounding": check,
            "timings_ms": {"retrieve": stage["ms"], "generate": gen_ms,
                           "total": round((time.perf_counter() - t0) * 1000, 2)},
        }
        if trace_path:
            trace_path.parent.mkdir(parents=True, exist_ok=True)
            with trace_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(result, ensure_ascii=False) + "\n")
        return result


def tuned_rag(chunking: str = "heading", **overrides) -> RAG:
    """The pipeline with the reranker weights and abstention threshold fit by `rageval eval`."""
    rag = RAG(Config(chunking=chunking, **overrides))
    tuned = ROOT / "pipeline" / "tuned.json"
    if tuned.exists():
        t = json.loads(tuned.read_text(encoding="utf-8"))
        rag.index.reranker.weights = t["reranker"]["weights"]
        rag.index.hybrid.weights = t["fusion"]["weights"]
        if "abstain_below" not in overrides:
            rag.config.abstain_below = t["abstention"]["abstain_below"]
    return rag
