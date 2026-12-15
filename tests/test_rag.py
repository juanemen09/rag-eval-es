import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from rageval import generate, grounding
from rageval.chunking import clean, heading_chunks
from rageval.pipeline import Config, Index, RAG


@pytest.fixture(scope="module")
def index():
    return Index("heading")


def test_clean_strips_anchors_and_includes():
    md = "# Título { #title }\n\n{* ../../docs_src/x.py hl[3] *}\n\n/// tip\n\nTexto\n\n///"
    out = clean(md)
    assert "{ #" not in out and "{*" not in out and "///" not in out and "Texto" in out


def test_heading_chunks_keep_section_path():
    chunks = heading_chunks({"a.md": "# Doc\n\nIntro larga del documento para chunk.\n\n## Uno\n\n### Dos\n\n"
                                     "Contenido de la sección dos con suficiente texto."})
    assert chunks[-1].header == "Doc > Uno > Dos"


# Identifier-heavy query: lexical retrieval finds it; word vectors have no vector for "CORSMiddleware".
@pytest.mark.parametrize("retriever", ["bm25", "hybrid", "hybrid+rerank"])
def test_keyword_query_finds_cors(index, retriever):
    rag = RAG(Config(retriever=retriever, k=10), index)
    hits, _ = rag.retrieve("¿Cómo configuro CORS con CORSMiddleware y allow_origins?")
    assert "tutorial/cors.md" in [index.chunks[i].doc for i, _ in hits]


# Paraphrase with no shared identifiers: this is what the dense retriever is for.
@pytest.mark.parametrize("retriever", ["dense", "hybrid", "hybrid+rerank"])
def test_paraphrase_query_finds_cors(index, retriever):
    rag = RAG(Config(retriever=retriever, k=10), index)
    hits, _ = rag.retrieve("middleware para permitir orígenes cruzados en el navegador")
    assert "tutorial/cors.md" in [index.chunks[i].doc for i, _ in hits]


def test_answer_has_valid_citations_and_trace(index, tmp_path):
    res = RAG(Config(), index).ask("¿Qué paquete instalo para recibir formularios?", trace_path=tmp_path / "t.jsonl")
    assert not res["abstained"] and "python-multipart" in res["answer"]
    assert res["grounding"]["verdict"] == "pass"
    assert json.loads((tmp_path / "t.jsonl").read_text())["id"] == res["id"]


def test_out_of_domain_question_abstains(index):
    res = RAG(Config(abstain_below=0.3), index).ask("¿Cómo entreno una regresión logística con scikit-learn?")
    assert res["abstained"] and res["answer"] == generate.ABSTAIN


def test_grounding_flags_invented_sentence():
    src = ["Para recibir formularios instala python-multipart."]
    ok = grounding.check("Para recibir formularios instala python-multipart. [1]", src)
    bad = grounding.check("FastAPI incluye un panel de facturación con Stripe. [1]", src)
    uncited = grounding.check("Instala python-multipart.", src)
    assert ok["verdict"] == "pass" and bad["verdict"] == "fail" and uncited["verdict"] == "fail"


def test_llm_generator_uses_sources_and_gate(index, monkeypatch):
    """The LLM path, with a stub client: an unsupported answer is replaced by an abstention."""
    calls = {}

    class Stub:
        def __init__(self, text):
            self.messages = SimpleNamespace(create=lambda **kw: calls.update(kw) or SimpleNamespace(
                content=[SimpleNamespace(type="text", text=text)]))

    rag = RAG(Config(generator="llm", abstain_below=0.0), index)
    monkeypatch.setattr(generate, "llm", lambda q, s: generate.__dict__["_real_llm"](q, s, client=Stub(
        "FastAPI trae soporte nativo para pagos con Stripe. [1]"), model="stub"))
    generate.__dict__["_real_llm"] = _real_llm
    res = rag.ask("¿Cómo configuro CORS?")
    assert "[1]" in calls["messages"][0]["content"] and calls["model"] == "stub"
    assert res["answer"].startswith(generate.ABSTAIN)


_real_llm = generate.llm


def test_api_ask():
    from rageval.api import app
    client = TestClient(app)
    assert client.get("/health").json() == {"status": "ok"}
    r = client.post("/ask", json={"question": "¿Cómo sirvo archivos estáticos?"})
    body = r.json()
    assert r.status_code == 200 and body["citations"] and "abstained" in body
