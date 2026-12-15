"""Render a traces .jsonl file as one self-contained HTML page: one card per question,
showing retrieval hits, reranker features, the answer, its citations and the grounding verdict."""
import html
import json
from pathlib import Path


def _card(t: dict) -> str:
    e = html.escape
    verdict = t["grounding"].get("verdict", "")
    color = {"pass": "#15803d", "fail": "#b91c1c", "abstained": "#b45309"}.get(verdict, "#475569")
    hits = "".join(f"<li><code>{e(h[0])}</code> {h[1]}</li>" for h in t["retrieval"]["hits"])
    feats = t["retrieval"].get("rerank_features", {})
    feat_rows = "".join(
        f"<tr><td><code>{e(cid)}</code></td>" + "".join(f"<td>{v}</td>" for v in f.values()) + "</tr>"
        for cid, f in feats.items())
    feat_head = "".join(f"<th>{e(k)}</th>" for k in next(iter(feats.values()), {}))
    sents = "".join(
        f"<li style='color:{'#15803d' if s['supported'] else '#b91c1c'}'>{e(s['sentence'])} "
        f"<small>(support {s['support']})</small></li>"
        for s in t["grounding"].get("sentences", []))
    cites = "".join(f"<li>[{c['n']}] <code>{e(c['doc'])}</code> {e(c['section'])}</li>" for c in t["citations"])
    return f"""<section>
<h2>{e(t['question'])}</h2>
<p><b style="color:{color}">{e(verdict)}</b> · confidence {t['confidence']} ·
{t['config']['retriever']}/{t['config']['chunking']} · {t['timings_ms']['total']} ms · <code>{t['id']}</code></p>
<p class="answer">{e(t['answer'])}</p>
<details><summary>Citations</summary><ul>{cites}</ul></details>
<details><summary>Grounding by sentence</summary><ul>{sents}</ul></details>
<details><summary>Retrieval hits</summary><ol>{hits}</ol>
{f"<table><tr><th>chunk</th>{feat_head}</tr>{feat_rows}</table>" if feats else ""}</details>
</section>"""


def write(path: str, out: str | None = None) -> str:
    traces = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    page = f"""<!doctype html><html lang="es"><meta charset="utf-8"><title>RAG traces</title>
<style>body{{font:15px/1.5 system-ui,sans-serif;max-width:900px;margin:2rem auto;padding:0 1rem}}
section{{border:1px solid #ddd;border-radius:8px;padding:1rem;margin:1rem 0}}h2{{font-size:1.05rem;margin:0}}
.answer{{background:#f8fafc;padding:.6rem;border-radius:6px}}table{{border-collapse:collapse;font-size:13px}}
td,th{{border:1px solid #e5e7eb;padding:2px 6px}}</style>
<h1>RAG traces ({len(traces)})</h1>{''.join(_card(t) for t in traces)}</html>"""
    out_path = Path(out) if out else Path(path).with_suffix(".html")
    out_path.write_text(page, encoding="utf-8")
    return str(out_path)
