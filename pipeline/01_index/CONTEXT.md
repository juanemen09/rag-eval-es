# 01_index: chunk and index the corpus

Input: `data/corpus/**/*.md` (FastAPI's Spanish docs, MIT; version in `data/CORPUS_VERSION.txt`).
Output: `rageval.pipeline.Index`: chunks plus BM25, dense and hybrid retrievers and the reranker.

Chunking strategies (`rageval/chunking.py`)
- `fixed`: 800-character windows, 100 overlap.
- `heading`: split on Markdown headings; each chunk carries its page title and section path as a
  contextual header that is indexed with the text.

Checks: docs under 200 characters are skipped; MkDocs syntax (anchors, includes, admonitions,
HTML) is stripped before chunking (`tests/test_rag.py::test_clean*`).
