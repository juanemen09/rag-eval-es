"""Spanish text normalization shared by every retriever and checker."""
import re
import unicodedata
from functools import lru_cache

import snowballstemmer
from spacy.lang.es.stop_words import STOP_WORDS

_WORD = re.compile(r"[a-z0-9_]+")
_STEM = snowballstemmer.stemmer("spanish")
_STOP = {unicodedata.normalize("NFKD", w).encode("ascii", "ignore").decode() for w in STOP_WORDS}
# question words that carry no topical signal in this corpus
_STOP |= {"como", "puedo", "tengo", "quiero", "hago", "fastapi", "api", "app", "aplicacion", "mi", "mis"}


def fold(text: str) -> str:
    """Lowercase and strip accents: 'Configuración' -> 'configuracion'."""
    text = unicodedata.normalize("NFKD", text.lower())
    return text.encode("ascii", "ignore").decode()


def words(text: str) -> list[str]:
    return _WORD.findall(fold(text))


@lru_cache(maxsize=200_000)
def _stem(word: str) -> str:
    return _STEM.stemWord(word)


def terms(text: str) -> list[str]:
    """Content terms for lexical matching: folded, stop words removed, stemmed."""
    return [_stem(w) for w in words(text) if w not in _STOP and len(w) > 1]


_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-ZÁÉÍÓÚÑ¿¡`*])|\n{2,}")


def sentences(text: str) -> list[str]:
    out = []
    for s in _SENT.split(text):
        s = re.sub(r"\s+", " ", s).strip(" -*>#")
        if len(s) >= 25:
            out.append(s)
    return out
