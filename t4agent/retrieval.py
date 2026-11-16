"""Passage chunking and BM25 retrieval over the eligible (pre-cutoff, labelled) corpus.

A passage is a half-open slice ``doc.text[start:end]`` with no leading or trailing whitespace,
so a passage's text is always a verbatim, citable span of its document.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from .unit import Doc

MAX_PASSAGE = 900
MIN_PASSAGE = 120

_SENT_SPLIT = re.compile(r"(?<=[.!?;])\s+(?=[\"'(\[$A-Z0-9])|\n+")
_WORD = re.compile(r"[a-z0-9]+(?:[.'][a-z0-9]+)*")
STOP = frozenset(
    """a an and are as at be been but by can could did do does each else for from had has have
    he her his how i if in into is it its may more most must no nor not of on or our out over
    own per same she should so some such than that the their them then there these they this
    those through to too under up very was we were what when where which while who whom why
    will with would you your using only given table each provide predict prediction support
    citations frozen evidence corpus passages passage reason cutoff post absent design
    claim claims interval point forecast""".split()
)


@dataclass(frozen=True)
class Passage:
    pid: str
    doc_id: str
    start: int
    end: int
    text: str


def _trimmed(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _pieces(text: str) -> list[tuple[int, int]]:
    """Sentence/line pieces as offsets, each piece at most MAX_PASSAGE characters."""
    out: list[tuple[int, int]] = []
    pos = 0
    for m in _SENT_SPLIT.finditer(text):
        out.append((pos, m.start()))
        pos = m.end()
    out.append((pos, len(text)))
    pieces: list[tuple[int, int]] = []
    for s, e in out:
        s, e = _trimmed(text, s, e)
        while e - s > MAX_PASSAGE:
            cut = text.rfind(" ", s + MIN_PASSAGE, s + MAX_PASSAGE)
            if cut <= s:
                cut = s + MAX_PASSAGE
            a, b = _trimmed(text, s, cut)
            if b > a:
                pieces.append((a, b))
            s, e = _trimmed(text, cut, e)
        if e > s:
            pieces.append((s, e))
    return pieces


def chunk(doc: Doc, target: int = 600) -> list[Passage]:
    text = doc.text
    passages: list[Passage] = []
    cur_s: int | None = None
    cur_e = 0
    for s, e in _pieces(text):
        if cur_s is None:
            cur_s, cur_e = s, e
            continue
        if e - cur_s <= target or cur_e - cur_s < MIN_PASSAGE:
            if e - cur_s <= MAX_PASSAGE:
                cur_e = e
                continue
        passages.append(_mk(doc, len(passages), cur_s, cur_e))
        cur_s, cur_e = s, e
    if cur_s is not None and cur_e > cur_s:
        passages.append(_mk(doc, len(passages), cur_s, cur_e))
    return passages


def _mk(doc: Doc, i: int, s: int, e: int) -> Passage:
    s, e = _trimmed(doc.text, s, e)
    return Passage(pid=f"{doc.doc_id}#{i}", doc_id=doc.doc_id, start=s, end=e, text=doc.text[s:e])


def tokens(text: str) -> list[str]:
    return [w for w in _WORD.findall(text.lower()) if w not in STOP and len(w) > 1]


class BM25:
    def __init__(self, passages: list[Passage], k1: float = 1.4, b: float = 0.75):
        self.passages = passages
        self.k1, self.b = k1, b
        self.tf = [Counter(tokens(p.text)) for p in passages]
        self.len = [sum(c.values()) for c in self.tf]
        self.avg = (sum(self.len) / len(self.len)) if self.len else 1.0
        df: Counter = Counter()
        for c in self.tf:
            df.update(c.keys())
        n = len(passages)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: Counter, indices: list[int]) -> list[tuple[float, int]]:
        out = []
        for i in indices:
            tf, ln = self.tf[i], self.len[i]
            s = 0.0
            for t, qw in query.items():
                f = tf.get(t)
                if not f:
                    continue
                s += qw * self.idf.get(t, 0.0) * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * ln / self.avg))
            out.append((s, i))
        out.sort(key=lambda x: (-x[0], x[1]))
        return out


def has_figure(text: str) -> bool:
    return bool(re.search(r"\d", text))
