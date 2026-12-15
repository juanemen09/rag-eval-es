"""Answer generation with numbered citations.

extractive (default, offline): picks the source sentences that best answer the question and cites
    each one. It cannot invent facts, which makes it a baseline for the groundedness gate.
llm (optional): Anthropic's Messages API, used when ANTHROPIC_API_KEY and RAG_LLM_MODEL are set.
    The prompt asks for citations and an explicit "not in the docs" answer; grounding.check()
    then verifies every sentence before the answer is returned.
"""
import os

from .text import sentences, terms

ABSTAIN = "No encontré esto en la documentación."


def extractive(question: str, sources: list[str], dense=None, max_sentences: int = 3,
               keep_ratio: float = 0.6) -> str:
    q = set(terms(question))
    qv = dense.embed(question) if dense is not None else None
    scored = []
    for n, src in enumerate(sources, start=1):
        for s in sentences(src):
            st = set(terms(s))
            if not st:
                continue
            cov = len(q & st) / len(q) if q else 0.0
            sim = float(dense.embed(s) @ qv) if qv is not None else 0.0
            # sentences that name an API (inline code) are usually the actionable ones;
            # earlier (better-ranked) sources win ties
            code = 0.15 if "`" in s else 0.0
            scored.append((0.6 * cov + 0.4 * max(sim, 0.0) + code - 0.02 * n, n, s))
    scored.sort(key=lambda x: -x[0])
    picked, seen = [], set()
    best = scored[0][0] if scored else 0.0
    for score, n, s in scored:
        if picked and score < keep_ratio * best:   # 0.6 chosen on the dev split
            break
        key = frozenset(terms(s))
        if key in seen:
            continue
        seen.add(key)
        picked.append(f"{s.rstrip('.:')}. [{n}]")
        if len(picked) == max_sentences:
            break
    return " ".join(picked) if picked else ABSTAIN


PROMPT = """Responde en español la pregunta usando SOLO las fuentes numeradas.
Cada oración debe terminar con la cita de su fuente, por ejemplo [1].
Si las fuentes no contienen la respuesta, responde exactamente: "{abstain}"

Fuentes:
{sources}

Pregunta: {question}"""


def llm_available() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY") and os.environ.get("RAG_LLM_MODEL"))


def llm(question: str, sources: list[str], client=None, model: str | None = None) -> str:
    if client is None:
        import anthropic
        client = anthropic.Anthropic()
    numbered = "\n\n".join(f"[{i}] {s}" for i, s in enumerate(sources, start=1))
    msg = client.messages.create(
        model=model or os.environ["RAG_LLM_MODEL"],
        max_tokens=600,
        messages=[{"role": "user", "content": PROMPT.format(abstain=ABSTAIN, sources=numbered,
                                                            question=question)}],
    )
    return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text").strip()
