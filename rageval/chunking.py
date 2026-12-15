"""Load the markdown corpus and split it into chunks.

Two strategies, so the evaluation can show what structure buys you:
  fixed   - sliding character windows that ignore the document's structure (the usual tutorial RAG)
  heading - one chunk per section, prefixed with the document title and heading path
            ("contextual chunk headers"); long sections are cut at paragraph boundaries.
"""
import re
from dataclasses import dataclass, field
from pathlib import Path

_ANCHOR = re.compile(r"\s*\{\s*#[^}]*\}")
_INCLUDE = re.compile(r"\{\*.*?\*\}")
_ADMONITION = re.compile(r"^///.*$", re.M)
_HTML = re.compile(r"<[^>]+>")
_HEADING = re.compile(r"^(#{1,4})\s+(.*)$")


@dataclass
class Chunk:
    id: str
    doc: str            # path relative to the corpus root, e.g. tutorial/cors.md
    title: str          # document title
    section: str        # heading path inside the document
    text: str
    meta: dict = field(default_factory=dict)

    @property
    def header(self) -> str:
        return f"{self.title} > {self.section}" if self.section else self.title


_EMOJI = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F]")


def clean(md: str) -> str:
    md = _INCLUDE.sub("", md)
    md = _ADMONITION.sub("", md)
    md = _ANCHOR.sub("", md)
    md = _HTML.sub(" ", md)
    md = _EMOJI.sub("", md)
    return re.sub(r"\n{3,}", "\n\n", md).strip()


def load_docs(root: Path) -> dict[str, str]:
    docs = {}
    for p in sorted(root.rglob("*.md")):
        text = clean(p.read_text(encoding="utf-8"))
        if len(text) > 200:  # skip stubs and banners
            docs[p.relative_to(root).as_posix()] = text
    return docs


def _title(text: str, doc: str) -> str:
    for line in text.splitlines():
        m = _HEADING.match(line)
        if m and len(m.group(1)) == 1:
            return m.group(2).strip()
    return doc


def fixed_chunks(docs: dict[str, str], size: int = 800, overlap: int = 100) -> list[Chunk]:
    out = []
    for doc, text in docs.items():
        title, step = _title(text, doc), size - overlap
        for i, start in enumerate(range(0, max(len(text) - overlap, 1), step)):
            out.append(Chunk(f"{doc}#f{i}", doc, title, "", text[start:start + size]))
    return out


def heading_chunks(docs: dict[str, str], max_chars: int = 1200) -> list[Chunk]:
    out = []
    for doc, text in docs.items():
        title = _title(text, doc)
        path: list[str] = []
        sections: list[tuple[str, list[str]]] = [("", [])]
        for line in text.splitlines():
            m = _HEADING.match(line)
            if m:
                level, name = len(m.group(1)), m.group(2).strip()
                if level == 1:
                    path = []
                else:
                    path = path[: level - 2] + [name]
                sections.append((" > ".join(path), []))
            else:
                sections[-1][1].append(line)
        n = 0
        for section, lines in sections:
            body = "\n".join(lines).strip()
            if len(body) < 40:
                continue
            for part in _split(body, max_chars):
                out.append(Chunk(f"{doc}#h{n}", doc, title, section, part))
                n += 1
    return out


def _split(body: str, max_chars: int) -> list[str]:
    parts, cur = [], ""
    for para in body.split("\n\n"):
        if cur and len(cur) + len(para) > max_chars:
            parts.append(cur.strip())
            cur = ""
        cur += para + "\n\n"
    if cur.strip():
        parts.append(cur.strip())
    return parts


STRATEGIES = {"fixed": fixed_chunks, "heading": heading_chunks}
