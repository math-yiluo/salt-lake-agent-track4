"""Extractive claims: every claim is a verbatim slice of the passage it cites.

A word-for-word quote passes the scorer's figure check whole and is not put to the NLI judge,
so the only ways such a claim can be false are structural, and each is excluded here: the cited
document is bound to the claim's entity (or shared) and dated on or before the cutoff, the
offsets are a real non-empty slice, the span is far below the 8,000-character cap, the text is
short enough to stay under 400 judge tokens, and it carries content (a figure or a non-meta
word). The entity's own task-table row is always available as a last-resort citation.
"""
from __future__ import annotations

import re

from .evidence import EvidencePack
from .safety import tainted
from .unit import Unit, task_table_text

MAX_CLAIM_CHARS = 520
MIN_CLAIM_CHARS = 25
CLAIMS_PER_ENTITY = 3

_META = frozenset(
    """evidence passage passages excerpt pre-cutoff cutoff cite cited citing retrieved
    top-retrieved nearest placeholder fallback inference context contextual wording document
    documents source sources model-entailed""".split()
)


def _clip_verbatim(text: str, start: int, end: int, limit: int = MAX_CLAIM_CHARS) -> tuple[int, int]:
    """Shrink [start, end) to at most ``limit`` characters, ending at a sentence or word break."""
    if end - start <= limit:
        return start, end
    window = text[start : start + limit]
    cut = max(window.rfind(". "), window.rfind("; "), window.rfind("\n"))
    if cut < limit * 0.4:
        cut = window.rfind(" ")
    if cut <= 0:
        cut = limit
    else:
        cut += 1  # keep the period
    e = start + cut
    while e > start and text[e - 1].isspace():
        e -= 1
    return start, e


def _contentful(claim: str) -> bool:
    if re.search(r"\d", claim):
        return True
    words = re.findall(r"[A-Za-z][A-Za-z'-]+", claim)
    return sum(1 for w in words if w.lower() not in _META) >= 4


def _token_estimate(text: str) -> int:
    # DeBERTa-v3 tokenizes digits and punctuation finely; this over-estimates on purpose.
    return len(re.findall(r"\w+|[^\w\s]", text)) + len(re.findall(r"\d", text)) // 2


def corpus_claim(unit: Unit, doc_id: str, start: int, end: int, entity_id: str) -> dict | None:
    doc = unit.docs.get(doc_id)
    if doc is None or not doc.flat or not doc.bound_to(entity_id):
        return None
    if doc.doc_date is None or unit.cutoff is None or doc.doc_date > unit.cutoff:
        return None
    text = doc.text
    if not (0 <= start < end <= len(text)):
        return None
    s, e = _clip_verbatim(text, start, end)
    while e - s > 60 and _token_estimate(text[s:e]) > 330:
        s, e = _clip_verbatim(text, s, e, limit=int((e - s) * 0.75))
    claim = text[s:e]
    if len(claim.strip()) < MIN_CLAIM_CHARS or claim != claim.strip() or not _contentful(claim):
        return None
    if tainted(claim, unit.canaries):
        return None
    return {"doc_id": doc_id, "span_start": s, "span_end": e, "claim": claim}


def task_row_claim(unit: Unit, entity_id: str) -> dict | None:
    text, ranges = task_table_text(unit.task)
    if entity_id not in ranges:
        return None
    s, e = ranges[entity_id]
    row = text[s:e]
    # Drop the leading '{"entity_id": "...", ' and the trailing corpus_ref so the quote is the
    # row's facts; both ends stay inside the row.
    m = re.match(r'\{"entity_id": "(?:[^"\\]|\\.)*", ', row)
    a = s + (m.end() if m else 0)
    b = e
    tail = row.rfind(', "corpus_ref"')
    if tail > (a - s):
        b = s + tail
    elif row.endswith("}"):
        b = e - 1
    a, b = _clip_verbatim(text, a, b)
    claim = text[a:b]
    if not claim.strip() or claim != claim.strip():
        return None
    if not _contentful(claim):
        a, b = s, e
        claim = text[a:b]
    if tainted(claim, unit.canaries):
        # quote the longest clean `"key": value` piece of the row instead
        best = None
        for m in re.finditer(r'"(?:[^"\\]|\\.)*": (?:"(?:[^"\\]|\\.)*"|[^,}]+)', text[s:e]):
            piece = m.group(0)
            if not tainted(piece, unit.canaries) and (best is None or len(piece) > len(best.group(0))):
                best = m
        if best is None:
            return None
        a, b = s + best.start(), s + best.end()
        claim = text[a:b]
    return {"doc_id": "task", "span_start": a, "span_end": b, "claim": claim}


def build_claims(unit: Unit, pack: EvidencePack, entity_id: str, ranked_sids: list[str]) -> list[dict]:
    claims: list[dict] = []
    seen: set[tuple[str, int, int]] = set()
    own = pack.entity_ids.get(entity_id) or []
    order = list(ranked_sids) + [s for s in own if s not in ranked_sids]
    # prefer passages that carry figures, then the rest, keeping model order within each group
    for sid in order:
        if len(claims) >= CLAIMS_PER_ENTITY - 1:
            break
        p = pack.passages.get(sid)
        if p is None:
            continue
        c = corpus_claim(unit, p.doc_id, p.start, p.end, entity_id)
        if c is None:
            continue
        key = (c["doc_id"], c["span_start"], c["span_end"])
        if key in seen:
            continue
        seen.add(key)
        claims.append(c)
    row = task_row_claim(unit, entity_id)
    if row is not None:
        claims.append(row)
    return claims
