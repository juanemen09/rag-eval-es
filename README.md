# rag-eval-es

A retrieval-augmented QA system over FastAPI's Spanish documentation, built around one rule:
**measure retrieval and answers before trusting either.** Every answer carries numbered
citations, can say "No encontré esto en la documentación." instead of guessing, passes a
groundedness check, and leaves a trace you can open to see why it answered what it did.

Runs fully offline on a laptop (no GPU, no API key). An LLM generator is optional.

```
$ python -m rageval ask "¿Qué paquete instalo para recibir formularios?"
... Para recibir archivos subidos y/o form data, primero instala `python-multipart`. [1] ...
[1] tutorial/request-forms-and-files.md - Formularios y archivos del request
confidence 0.758 | grounding pass | 5.22 ms | trace ece98671433d
```

## What's inside

| Piece | Where | What it does |
|---|---|---|
| Chunking | `rageval/chunking.py` | `fixed` (800 chars, 100 overlap) vs `heading` (split on Markdown headings, each chunk prefixed with page title + section path) |
| Lexical retrieval | `rageval/retrievers.py` | BM25 with Spanish Snowball stemming, accent folding, stopwords |
| Dense retrieval | `rageval/retrievers.py` | IDF-weighted average of spaCy Spanish word vectors with the first principal component removed (SIF). A small offline stand-in for a neural embedding model behind the same `.search()` interface |
| Hybrid | `rageval/retrievers.py` | Weighted reciprocal rank fusion of BM25 + dense |
| Reranker | `rageval/rerank.py` | Second stage over the top 30: query-term coverage (IDF-weighted), header match, dense and BM25 scores; weights fitted on dev |
| Abstention | `rageval/pipeline.py` | Answers only if the best chunk covers enough of the query |
| Generation | `rageval/generate.py` | `extractive` (picks and cites source sentences, can't invent) or `llm` (Anthropic API, prompt requires citations) |
| Groundedness gate | `rageval/grounding.py` | Every sentence must cite a source and be supported by it; a failing LLM answer is replaced by an abstention |
| Traces | `traces/*.jsonl`, `python -m rageval traces` | Per query: candidates, reranker features, confidence, sources, answer, grounding verdict, timings. HTML viewer included |
| Evaluation | `rageval/evaluate.py` | 7 configs, dev/test split, retrieval + end-to-end metrics |
| API | `rageval/api.py` | FastAPI: `GET /health`, `POST /ask` |

The repo is laid out as numbered stages with a contract per stage (`AGENTS.md`,
`pipeline/*/CONTEXT.md`), following the Interpretable Context Methodology folder structure.

## Evaluation

Gold set: `data/qa_gold.jsonl`, 46 Spanish questions written against the docs. 40 have a gold
page and an expected API name in the answer (e.g. `python-multipart`, `Depends`); 6 are about
things the docs don't cover (Kafka, Stripe, Sentry, scikit-learn...) and should be refused.
Odd ids are **dev** (everything fitted is fitted here), even ids are **test** (only measured).

Retrieval on the test split (20 answerable questions, MRR@10):

| | fixed chunks | heading chunks |
|---|---|---|
| dense (word vectors) | 0.38 | 0.41 |
| BM25 | **0.81** | 0.79 |
| hybrid (RRF) | 0.74 | 0.70 |
| hybrid + rerank | | 0.76 (Hit@5 0.90) |

End to end on test (`hybrid+rerank/heading`, extractive): answer-or-abstain accuracy 0.87,
answers containing the expected API name 0.55, grounded sentences 0.99, p50 latency ~5 ms.
Full tables: `pipeline/03_report/output/report.md`. Per-question traces:
`pipeline/02_eval/output/traces_test.html`.

### What the numbers say

- **On this corpus BM25 beats the hybrid.** Developer questions are full of identifiers
  (`CORSMiddleware`, `allow_origins`) that word vectors don't know. Hybrid only pays off on
  paraphrases ("middleware para permitir orígenes cruzados"), where BM25 misses and dense finds
  the page; `tests/test_rag.py` pins both cases. Without the eval I would have shipped the hybrid
  because it "should" be better.
- **The reranker recovers most of what fusion loses** (0.70 → 0.76 MRR) but doesn't pass BM25
  alone. With a neural embedding model the dense side should improve; the harness is the way to
  check that instead of assuming it.
- **Lexical confidence can't separate answerable from unanswerable questions well.** The fitted
  threshold only refuses clearly off-topic questions. In LLM mode the prompt's explicit refusal
  plus the groundedness gate cover this; with the extractive generator it stays a known gap.
- **Extractive answers are safe but blunt**: 0.99 grounded, yet only 55% contain the exact API
  name the question needs. That gap is what an LLM generator is for, behind the same gate.
- The gold set is small (46 questions) and written by the same person as the system, so treat
  differences of a few points as noise.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install https://github.com/explosion/spacy-models/releases/download/es_core_news_md-3.8.0/es_core_news_md-3.8.0-py3-none-any.whl

python -m rageval ask "¿Cómo declaro un parámetro de query opcional?" --trace
python -m rageval eval          # writes pipeline/02_eval/output + pipeline/tuned.json
python -m rageval report        # writes pipeline/03_report/output/report.md
python -m rageval traces traces/ask.jsonl -o traces.html
uvicorn rageval.api:app --reload    # POST /ask {"question": "..."}
pytest -q
```

Optional LLM generator: set `ANTHROPIC_API_KEY` and `RAG_LLM_MODEL` (a Claude model id), then
`python -m rageval ask "..." --generator llm`. The groundedness gate runs on its output too.

## Data

`data/corpus/` is FastAPI's Spanish documentation (`docs/es/docs`, MIT license, see
`data/CORPUS_LICENSE.txt`; commit in `data/CORPUS_VERSION.txt`). The questions in
`data/qa_gold.jsonl` are original.

---

### En español

RAG en español sobre la documentación de FastAPI, con citas, abstención, chequeo de que cada
oración está respaldada por su fuente, trazas por consulta y un arnés de evaluación con split
dev/test que compara 7 configuraciones. Hallazgo principal: en documentación técnica BM25 le gana
al híbrido con vectores de palabras; el reranker recupera parte de la diferencia. Todo corre sin
GPU ni API key.
