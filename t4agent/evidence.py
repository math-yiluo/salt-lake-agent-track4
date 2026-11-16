"""Select the passages each model call sees.

Shared documents (``shared: true``) are shown once for the whole unit; documents bound to one
entity are shown under that entity. Small documents are shown whole; large ones (SEC filings)
are reduced to their best BM25 passages for a query built from the task prompt, the target and
the entity's own row.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from .retrieval import BM25, Passage, chunk, tokens
from .safety import mask
from .unit import Unit

TOTAL_CHAR_BUDGET = 80_000
SHARED_SHARE = 0.4
WHOLE_DOC_CHARS = 3_500


@dataclass
class EvidencePack:
    passages: dict[str, Passage]  # short id -> passage
    shared_ids: list[str]
    entity_ids: dict[str, list[str]]  # entity_id -> short ids of its own passages
    by_doc_rank: dict[str, list[str]] = field(default_factory=dict)  # entity -> ranked all ids


def _query(unit: Unit, row: dict | None) -> Counter:
    q: Counter = Counter()
    for t in tokens(str(unit.task.get("prompt", ""))):
        q[t] += 1.0
    tgt = unit.target
    for t in tokens(str(tgt.get("name", "")).replace("_", " ")):
        q[t] += 1.5
    for a in (tgt.get("label_assertions") or {}).values():
        for t in tokens(str(a)):
            q[t] += 0.5
    if row:
        for k, v in row.items():
            if k in ("corpus_ref",):
                continue
            if isinstance(v, str):
                for t in tokens(v.replace("_", " ")):
                    q[t] += 2.0
    # dampen very frequent prompt words
    return Counter({t: min(w, 3.0) for t, w in q.items()})


def _select(bm: BM25, idx: list[int], query: Counter, budget: int, per_doc_max: int = 12) -> list[int]:
    if not idx:
        return []
    total = sum(len(bm.passages[i].text) for i in idx)
    if total <= budget:
        return sorted(idx)
    ranked = bm.scores(query, idx)
    chosen: list[int] = []
    used = 0
    per_doc: Counter = Counter()
    for score, i in ranked:
        p = bm.passages[i]
        if per_doc[p.doc_id] >= per_doc_max:
            continue
        if used + len(p.text) > budget:
            continue
        chosen.append(i)
        used += len(p.text)
        per_doc[p.doc_id] += 1
        if used >= budget * 0.97:
            break
    return sorted(chosen)


def build_pack(unit: Unit, char_budget: int = TOTAL_CHAR_BUDGET) -> EvidencePack:
    docs = unit.eligible_docs(citable=False)
    all_passages: list[Passage] = []
    for d in docs:
        all_passages.extend(chunk(d))
    bm = BM25(all_passages) if all_passages else None
    doc_of = {d.doc_id: d for d in docs}

    shared_idx = [i for i, p in enumerate(all_passages) if doc_of[p.doc_id].shared]
    rows = {r["entity_id"]: r for r in unit.entities if "entity_id" in r}
    ents = unit.entity_ids
    own_idx: dict[str, list[int]] = {e: [] for e in ents}
    for i, p in enumerate(all_passages):
        d = doc_of[p.doc_id]
        if d.shared or not d.entity_ids:
            continue
        for e in d.entity_ids:
            if e in own_idx:
                own_idx[e].append(i)

    shared_total = sum(len(all_passages[i].text) for i in shared_idx)
    own_total = sum(len(all_passages[i].text) for e in ents for i in own_idx[e])
    if shared_total + own_total <= char_budget:
        shared_budget, own_budget = shared_total, max(1, own_total)
    elif not own_total:
        shared_budget, own_budget = char_budget, 1
    elif not shared_total:
        shared_budget, own_budget = 0, char_budget
    else:
        shared_budget = min(shared_total, int(char_budget * SHARED_SHARE))
        own_budget = char_budget - shared_budget
    per_entity = own_budget // max(1, len(ents))

    passages: dict[str, Passage] = {}
    shared_ids: list[str] = []
    entity_ids: dict[str, list[str]] = {e: [] for e in ents}
    seen: dict[int, str] = {}

    if bm is not None and shared_idx:
        q = _query(unit, None)
        for i in _select(bm, shared_idx, q, shared_budget, per_doc_max=40):
            sid = f"S{len(shared_ids) + 1}"
            passages[sid] = all_passages[i]
            shared_ids.append(sid)
            seen[i] = sid
    for k, e in enumerate(ents, start=1):
        if bm is None or not own_idx[e]:
            continue
        q = _query(unit, rows.get(e))
        for i in _select(bm, own_idx[e], q, per_entity):
            if i in seen:  # a document bound to several entities: show it once per entity anyway
                sid = seen[i]
            else:
                sid = f"E{k}.{len(entity_ids[e]) + 1}"
                passages[sid] = all_passages[i]
                seen[i] = sid
            entity_ids[e].append(sid)
    return EvidencePack(passages=passages, shared_ids=shared_ids, entity_ids=entity_ids)


def render(pack: EvidencePack, unit: Unit, ids: list[str]) -> str:
    out = []
    last_doc = None
    for sid in ids:
        p = pack.passages[sid]
        d = unit.docs[p.doc_id]
        if p.doc_id != last_doc:
            title = (d.title or "").strip()[:140]
            out.append(f"--- document {p.doc_id} (dated {d.doc_date}){': ' + title if title else ''}")
            last_doc = p.doc_id
        out.append(f"[{sid}] {mask(p.text)}")
    return "\n".join(out)
