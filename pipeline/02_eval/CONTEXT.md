# 02_eval: measure before trusting

Input: the index and `data/qa_gold.jsonl` (46 Spanish questions: 40 answerable with the gold page
and an expected API term, 6 that the docs cannot answer).
Split: odd ids = dev (used to fit), even ids = test (only measured).

Steps (`rageval/evaluate.py`)
1. Retrieval metrics for 7 configs (3 retrievers x 2 chunkings + hybrid+rerank): Hit@1, Hit@5,
   Recall@5, MRR@10, nDCG@10, p50 latency.
2. Fit on dev: hybrid fusion weights, reranker feature weights, abstention threshold.
3. End to end on test: answer-or-abstain accuracy, expected-term hit rate, grounded-sentence
   ratio, latency p50/p95. One trace per question in `output/traces_test.jsonl`.

Outputs: `output/results.json`, `output/traces_test.jsonl`, `../tuned.json` (fitted params).
Check: re-running gives the same numbers (no randomness).
