# AGENTS.md

Entry point for anyone (person or coding agent) working in this repo. The folder layout is the
architecture: each numbered stage in `pipeline/` has a `CONTEXT.md` that states its inputs,
outputs and checks. Read the stage's contract before changing it.

| Stage | Reads | Writes | Command |
|---|---|---|---|
| `pipeline/01_index` | `data/corpus/*.md` | in-memory index (chunks, BM25, dense) | built on demand |
| `pipeline/02_eval` | index + `data/qa_gold.jsonl` | `output/results.json`, `output/traces_test.jsonl`, `pipeline/tuned.json` | `python -m rageval eval` |
| `pipeline/03_report` | `02_eval/output/results.json` | `output/report.md` | `python -m rageval report` |

Rules
- Anything fitted (fusion weights, reranker weights, abstention threshold) is fitted on the dev
  split only (odd question ids). The test split (even ids) is only ever measured.
- Do not edit `data/qa_gold.jsonl` to make a number go up. Add questions; don't rewrite them.
- Every answer must cite chunks that exist, and every answer path writes a trace.
- `pytest -q` must pass before a change is done.

Code lives in `rageval/`; the stages above are thin contracts around it.
