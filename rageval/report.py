"""Render results.json as a markdown report."""
import json
from pathlib import Path

COLS = ["hit@1", "hit@5", "recall@5", "mrr@10", "ndcg@10", "p50_ms"]


def render(results: dict) -> str:
    r = results
    lines = ["# Evaluation report", "",
             f"Gold set: {r['split']['dev']} dev and {r['split']['test']} test questions "
             f"(Spanish; test includes unanswerable ones). Chunks: "
             + ", ".join(f"{k} {v}" for k, v in r["chunks"].items()) + ".", "",
             "## Retrieval on the test split", "",
             "| config | " + " | ".join(COLS) + " |", "|" + "---|" * (len(COLS) + 1)]
    for row in r["retrieval_test"]:
        lines.append(f"| {row['config']} | " + " | ".join(str(row[c]) for c in COLS) + " |")
    e = r["end_to_end_test"]
    t = r["tuned_on_dev"]
    lines += ["", "## End to end on the test split", "",
              f"Config: `{e['config']['retriever']}/{e['config']['chunking']}`, "
              f"generator `{e['config']['generator']}`, abstain below {e['config']['abstain_below']}.", "",
              f"- Answer-or-abstain decision accuracy: {e['answer_or_abstain_accuracy']}",
              f"- Answers containing the expected API name: {e['answered_with_expected_term']}",
              f"- Grounded sentence ratio: {e['grounded_sentence_ratio']}",
              f"- Latency p50 / p95: {e['p50_ms']} / {e['p95_ms']} ms", "",
              "## Fit on the dev split only", "",
              f"- Fusion weights (BM25, dense): `{t['fusion']['weights']}` (dev MRR@10 {t['fusion']['dev_mrr@10']})",
              f"- Reranker weights: `{t['reranker']['weights']}` (dev MRR@10 {t['reranker']['dev_mrr@10']})",
              f"- Abstention threshold: {t['abstention']['abstain_below']} "
              f"(dev decision accuracy {t['abstention']['dev_decision_accuracy']})", ""]
    return "\n".join(lines)


def write(results_path: Path, out_path: Path) -> str:
    md = render(json.loads(results_path.read_text(encoding="utf-8")))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(md, encoding="utf-8")
    return md
