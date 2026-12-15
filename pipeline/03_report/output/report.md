# Evaluation report

Gold set: 23 dev and 23 test questions (Spanish; test includes unanswerable ones). Chunks: fixed 1032, heading 1230.

## Retrieval on the test split

| config | hit@1 | hit@5 | recall@5 | mrr@10 | ndcg@10 | p50_ms |
|---|---|---|---|---|---|---|
| dense/fixed | 0.3 | 0.45 | 0.5 | 0.382 | 0.416 | 0.44 |
| bm25/fixed | 0.7 | 0.95 | 0.95 | 0.81 | 0.848 | 0.73 |
| hybrid/fixed | 0.65 | 0.85 | 0.95 | 0.739 | 0.801 | 1.26 |
| dense/heading | 0.35 | 0.5 | 0.5 | 0.407 | 0.441 | 0.44 |
| bm25/heading | 0.65 | 0.9 | 0.95 | 0.79 | 0.844 | 0.67 |
| hybrid/heading | 0.55 | 0.9 | 0.95 | 0.695 | 0.78 | 1.4 |
| hybrid+rerank/heading | 0.65 | 0.9 | 0.9 | 0.755 | 0.812 | 2.53 |

## End to end on the test split

Config: `hybrid+rerank/heading`, generator `extractive`, abstain below 0.05.

- Answer-or-abstain decision accuracy: 0.87
- Answers containing the expected API name: 0.55
- Grounded sentence ratio: 0.988
- Latency p50 / p95: 5.34 / 8.34 ms

## Fit on the dev split only

- Fusion weights (BM25, dense): `[1.8, 0.19999999999999996]` (dev MRR@10 0.77)
- Reranker weights: `{'coverage': 0.2, 'header': 0.3, 'dense': 0.5, 'bm25': 0.0}` (dev MRR@10 0.852)
- Abstention threshold: 0.05 (dev decision accuracy 0.913)
