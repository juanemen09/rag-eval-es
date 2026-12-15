"""HTTP API:  uvicorn rageval.api:app --port 8000   then POST /ask {"question": "..."}"""
from functools import lru_cache

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .pipeline import ROOT, RETRIEVERS, tuned_rag

app = FastAPI(title="rag-eval-es", description="Spanish RAG over the FastAPI docs, with citations and traces.")


class Ask(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    retriever: str = Field("hybrid+rerank", pattern="|".join(r.replace("+", r"\+") for r in RETRIEVERS))
    trace: bool = False


@lru_cache(maxsize=len(RETRIEVERS))
def _rag(retriever: str):
    return tuned_rag(retriever=retriever)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask(body: Ask):
    res = _rag(body.retriever).ask(body.question, trace_path=ROOT / "traces" / "api.jsonl")
    if body.trace:
        return res
    return {k: res[k] for k in ("id", "answer", "abstained", "confidence", "citations")} | {
        "grounding": res["grounding"].get("verdict")}
