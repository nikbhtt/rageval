"""Small, dependency-free text helpers shared by the metrics."""
from __future__ import annotations

import re

STOPWORDS = frozenset(
    """a an the and or but if then so of to in on at by for with from as is are was were be been being
    it its this that these those there here which who whom whose what when where why how do does did done
    can could should would may might must will shall not no yes you your we our they their he she his her
    i me my us them than too very also just only into over under about after before up down out per via""".split()
)

_TOKEN = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")
_NUMBER = re.compile(r"(?<![a-z0-9])(?:\d+(?:[.,]\d+)*)(?:\s?%)?")
_CITATION = re.compile(r"\[(\d{1,3})\]")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
_ABBREV = re.compile(r"\b(e\.g|i\.e|etc|vs|approx|no|inc|ltd)\.$", re.I)

REFUSAL_PATTERNS = (
    "i don't know", "i do not know", "not in the provided", "not mentioned in", "no information",
    "cannot find", "can't find", "couldn't find", "could not find", "unable to answer",
    "the context does not", "the documents do not", "not enough information",
)


def tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def content_tokens(text: str) -> list[str]:
    return [t for t in tokens(text) if t not in STOPWORDS]


def numbers(text: str) -> set[str]:
    """Numbers as written, normalised so '1,200' == '1200' and '15 %' == '15%'."""
    out = set()
    for m in _NUMBER.findall(text.lower()):
        n = m.replace(" ", "").replace(",", "")
        n = n.rstrip("%").rstrip(".")
        if n:
            out.add(n)
    return out


def citations(text: str) -> list[int]:
    return [int(x) for x in _CITATION.findall(text)]


def strip_citations(text: str) -> str:
    return _CITATION.sub("", text)


def sentences(text: str) -> list[str]:
    """Split an answer into claim-sized sentences, keeping common abbreviations intact."""
    parts: list[str] = []
    for chunk in re.split(r"\n+|^\s*[-*]\s+", text.strip(), flags=re.M):
        chunk = chunk.strip()
        if not chunk:
            continue
        buf = ""
        for piece in _SENT_SPLIT.split(chunk):
            buf = f"{buf} {piece}".strip() if buf else piece
            if not _ABBREV.search(buf):
                parts.append(buf)
                buf = ""
        if buf:
            parts.append(buf)
    return [p for p in parts if content_tokens(strip_citations(p))]


def is_refusal(text: str) -> bool:
    low = text.lower()
    return any(p in low for p in REFUSAL_PATTERNS)


def token_f1(prediction: str, reference: str) -> float:
    """SQuAD-style token F1 over content tokens."""
    p, r = content_tokens(strip_citations(prediction)), content_tokens(reference)
    if not p or not r:
        return float(p == r)
    rc: dict[str, int] = {}
    for t in r:
        rc[t] = rc.get(t, 0) + 1
    common = 0
    for t in p:
        if rc.get(t, 0) > 0:
            common += 1
            rc[t] -= 1
    if common == 0:
        return 0.0
    prec, rec = common / len(p), common / len(r)
    return 2 * prec * rec / (prec + rec)
