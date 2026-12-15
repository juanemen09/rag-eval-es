"""Groundedness check: is every sentence of an answer supported by the chunk it cites?

A sentence counts as supported when at least `threshold` of its content terms appear in the cited
chunks. It is a lexical check, cheap and deterministic: it catches invented facts and wrong
citations, not paraphrases that change meaning. Use it as a gate, with an LLM judge or a person
as the next check for anything it lets through.
"""
import re

from .text import terms

_CITE = re.compile(r"\[(\d+)\]")


def check(answer: str, sources: list[str], threshold: float = 0.6) -> dict:
    results = []
    for sent in [s.strip() for s in re.split(r"(?<=\])\s+|(?<=[.!?])\s+(?!\[)|\n+", answer) if s.strip()]:
        cites = [int(n) for n in _CITE.findall(sent)]
        body = set(terms(_CITE.sub("", sent)))
        if not body:
            continue
        cited = [sources[n - 1] for n in cites if 0 < n <= len(sources)]
        pool = set(t for src in cited for t in terms(src))
        support = len(body & pool) / len(body) if cited else 0.0
        results.append({"sentence": sent, "citations": cites, "support": round(support, 3),
                        "supported": bool(cited) and support >= threshold})
    n = len(results)
    return {
        "sentences": results,
        "grounded_ratio": round(sum(r["supported"] for r in results) / n, 3) if n else 1.0,
        "verdict": "pass" if n and all(r["supported"] for r in results) else ("pass" if not n else "fail"),
    }
