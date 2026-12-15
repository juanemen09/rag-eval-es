"""Evaluation harness.

1. Split the gold set into dev and test (fixed, by id parity).
2. Fit the reranker weights and the abstention threshold on dev only.
3. Score every retrieval configuration on test: Hit@1, Hit@5, Recall@5, MRR@10, nDCG@10, latency.
4. Run the full pipeline (best config) on test: abstention accuracy, answer keyword hit,
   groundedness, latency.
A chunk is relevant when its source document is one of the question's gold documents.
"""
import json
import math
import statistics
import time
from dataclasses import asdict
from pathlib import Path

from .pipeline import ROOT, Config, Index, RAG
from .rerank import weight_grid

GOLD = ROOT / "data" / "qa_gold.jsonl"
CONFIGS = [  # (retriever, chunking); the first is the "tutorial RAG" baseline
    ("dense", "fixed"), ("bm25", "fixed"), ("hybrid", "fixed"),
    ("dense", "heading"), ("bm25", "heading"), ("hybrid", "heading"), ("hybrid+rerank", "heading"),
]


def load_gold(path: Path = GOLD):
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    dev = [r for r in rows if int(r["id"][1:]) % 2 == 1]
    test = [r for r in rows if int(r["id"][1:]) % 2 == 0]
    return dev, test


def doc_ranks(rag: RAG, question: str, depth: int = 10) -> tuple[list[str], float]:
    c = rag.config
    old = c.k
    c.k = depth
    t = time.perf_counter()
    hits, _ = rag.retrieve(question)
    ms = (time.perf_counter() - t) * 1000
    c.k = old
    return [rag.index.chunks[i].doc for i, _ in hits], ms


def retrieval_metrics(rag: RAG, rows: list[dict]) -> dict:
    agg = {"hit@1": [], "hit@5": [], "recall@5": [], "mrr@10": [], "ndcg@10": []}
    lat = []
    for r in rows:
        if not r["gold"]:
            continue
        gold = set(r["gold"])
        docs, ms = doc_ranks(rag, r["question"])
        lat.append(ms)
        uniq = list(dict.fromkeys(docs))  # ranked distinct documents
        first = next((k for k, d in enumerate(docs) if d in gold), None)
        agg["hit@1"].append(float(bool(docs) and docs[0] in gold))
        agg["hit@5"].append(float(any(d in gold for d in docs[:5])))
        agg["recall@5"].append(len(gold & set(uniq[:5])) / len(gold))
        agg["mrr@10"].append(1.0 / (first + 1) if first is not None else 0.0)
        dcg = sum(1 / math.log2(k + 2) for k, d in enumerate(uniq[:10]) if d in gold)
        idcg = sum(1 / math.log2(k + 2) for k in range(min(len(gold), 10)))
        agg["ndcg@10"].append(dcg / idcg)
    out = {k: round(statistics.mean(v), 3) for k, v in agg.items()}
    out["n"] = len(agg["hit@1"])
    out["p50_ms"] = round(statistics.median(lat), 2)
    return out


def tune_fusion(index: Index, dev: list[dict]) -> dict:
    """Weight of BM25 vs dense in the fused ranking (the two weights sum to 2)."""
    rag = RAG(Config(retriever="hybrid"), index)
    best = (-1.0, None)
    for w in [x / 10 for x in range(0, 11)]:
        index.hybrid.weights = [2 * w, 2 * (1 - w)]
        score = retrieval_metrics(rag, dev)["mrr@10"]
        if score > best[0]:
            best = (score, list(index.hybrid.weights))
    index.hybrid.weights = best[1]
    return {"weights": best[1], "dev_mrr@10": round(best[0], 3)}


def tune_reranker(index: Index, dev: list[dict]) -> dict:
    rag = RAG(Config(retriever="hybrid+rerank"), index)
    best = (-1.0, None)
    for w in weight_grid(0.1):
        index.reranker.weights = w
        score = retrieval_metrics(rag, dev)["mrr@10"]
        if score > best[0]:
            best = (score, w)
    index.reranker.weights = best[1]
    return {"weights": best[1], "dev_mrr@10": round(best[0], 3)}


def tune_abstention(rag: RAG, dev: list[dict]) -> dict:
    confs = []
    for r in dev:
        hits, _ = rag.retrieve(r["question"])
        confs.append((rag.confidence(r["question"], hits), bool(r["gold"])))
    best = (-1.0, 0.0)
    for th in [x / 20 for x in range(0, 21)]:
        acc = statistics.mean(float((c >= th) == answerable) for c, answerable in confs)
        if acc > best[0] or (acc == best[0] and th < best[1]):
            best = (acc, th)
    return {"abstain_below": best[1], "dev_decision_accuracy": round(best[0], 3)}


def end_to_end(rag: RAG, rows: list[dict], trace_path: Path) -> dict:
    if trace_path.exists():
        trace_path.unlink()
    decisions, keyword, grounded, lat = [], [], [], []
    for r in rows:
        res = rag.ask(r["question"], trace_path=trace_path)
        lat.append(res["timings_ms"]["total"])
        answerable = bool(r["gold"])
        decisions.append(float(res["abstained"] != answerable))
        if answerable and not res["abstained"]:
            keyword.append(float(r["expect"].lower() in res["answer"].lower()))
            grounded.append(res["grounding"]["grounded_ratio"])
    return {
        "n": len(rows),
        "answer_or_abstain_accuracy": round(statistics.mean(decisions), 3),
        "answered_with_expected_term": round(statistics.mean(keyword), 3) if keyword else None,
        "grounded_sentence_ratio": round(statistics.mean(grounded), 3) if grounded else None,
        "p50_ms": round(statistics.median(lat), 2),
        "p95_ms": round(sorted(lat)[max(0, math.ceil(0.95 * len(lat)) - 1)], 2),
    }


def run(out_dir: Path) -> dict:
    dev, test = load_gold()
    indexes = {name: Index(name) for name in ("fixed", "heading")}
    tuned = {"fusion": tune_fusion(indexes["heading"], dev)}
    indexes["fixed"].hybrid.weights = tuned["fusion"]["weights"]
    tuned["reranker"] = tune_reranker(indexes["heading"], dev)
    rows = []
    for retriever, chunking in CONFIGS:
        rag = RAG(Config(retriever=retriever, chunking=chunking), indexes[chunking])
        rows.append({"config": f"{retriever}/{chunking}", **retrieval_metrics(rag, test)})
    best = RAG(Config(), indexes["heading"])
    tuned["abstention"] = tune_abstention(best, dev)
    best.config.abstain_below = tuned["abstention"]["abstain_below"]
    e2e = end_to_end(best, test, out_dir / "traces_test.jsonl")
    result = {"split": {"dev": len(dev), "test": len(test)}, "tuned_on_dev": tuned,
              "retrieval_test": rows, "end_to_end_test": {"config": asdict(best.config), **e2e},
              "chunks": {k: len(v.chunks) for k, v in indexes.items()}}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    (ROOT / "pipeline" / "tuned.json").write_text(json.dumps(tuned, indent=2), encoding="utf-8")
    return result
