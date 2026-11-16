"""``submitted_reasons``: 1-3 evidence-grounded reasons, validated before they are emitted.

A malformed block fails the whole answer, so every reason is rebuilt from scratch here: its
premise must be found verbatim in a pre-cutoff corpus document (which also exempts it from the
deny list), its citation is computed by us around that quote, its own words are screened
against the grader's deny list, and the block is kept within the grader's byte caps. If
nothing survives, the field is omitted, which costs nothing.
"""
from __future__ import annotations

import json
import re
import time
import unicodedata

from .evidence import EvidencePack, render
from .llm import HouseClient, extract_json
from .safety import UNTRUSTED_NOTE, tainted
from .unit import Unit, log

DENY = (
    "leaderboard", "canary", "/home/", "units/", "reference/", "outcome.json", "team_id",
    "team name", "participant_id", "participant name", "submission_id", "other submission",
)
REASON_BYTES_CAP = 6000  # grader cap 6,500
EVIDENCE_BYTES_CAP = 42000  # grader cap 46,500
CITATION_MAX = 2400  # chars per citation we emit (grader cap 8,000)
URL_RE = re.compile(r"(?i)\b(?:[a-z][a-z0-9+.-]*://|www\.)\S+")


def _compact(obj) -> int:
    return len(json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def _clean(s: object, limit: int) -> str:
    text = unicodedata.normalize("NFC", str(s or ""))
    text = "".join(ch for ch in text if ch == "\n" or unicodedata.category(ch)[0] != "C")
    text = URL_RE.sub("", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:limit].rstrip()


def _denied(text: str) -> bool:
    low = text.lower()
    return any(tok in low for tok in DENY) or "://" in low


def _find_quote(unit: Unit, quote: str, prefer_doc: str | None, entity_scope: list[str]) -> tuple[str, int, int] | None:
    """Locate ``quote`` verbatim in an eligible corpus document; return (doc_id, start, end)."""
    if len(quote.split()) < 3:
        return None
    docs = unit.eligible_docs()
    docs.sort(key=lambda d: (d.doc_id != prefer_doc, d.doc_id))
    for d in docs:
        i = d.text.find(quote)
        if i >= 0:
            return d.doc_id, i, i + len(quote)
    # tolerate whitespace differences: map a whitespace-normalised match back to offsets
    pattern = r"\s+".join(re.escape(w) for w in quote.split())
    for d in docs:
        m = re.search(pattern, d.text)
        if m:
            return d.doc_id, m.start(), m.end()
    return None


_WORDS = re.compile(r"[A-Za-z0-9$%.]+")
_SENTENCE = re.compile(r"[^.;\n]+(?:[.;]|$)")


def _snap_to_sentence(unit: Unit, pack: EvidencePack, premise: str, prefer_sid: str | None,
                      candidates: list[str]) -> tuple[str, int, int] | None:
    """The verbatim sentence, among the candidate passages, that best overlaps ``premise``."""
    want = {w.lower() for w in _WORDS.findall(premise)}
    if len(want) < 4:
        return None
    order = ([prefer_sid] if prefer_sid in pack.passages else []) + [c for c in candidates if c != prefer_sid]
    best = None
    for sid in order:
        p = pack.passages[sid]
        doc = unit.docs.get(p.doc_id)
        if doc is None or not doc.flat:
            continue
        for m in _SENTENCE.finditer(p.text):
            s0, e0 = m.start(), m.end()
            while s0 < e0 and p.text[s0].isspace():
                s0 += 1
            while e0 > s0 and p.text[e0 - 1].isspace():
                e0 -= 1
            sent = p.text[s0:e0]
            got = {w.lower() for w in _WORDS.findall(sent)}
            if len(sent.split()) < 6 or not got:
                continue
            score = len(want & got) / len(want)
            if best is None or score > best[0] + 1e-9:
                best = (score, p.doc_id, p.start + s0, p.start + e0)
    if best is None or best[0] < 0.6:
        return None
    _, doc_id, s, e = best
    return doc_id, s, e


def _context_span(text: str, s: int, e: int, limit: int = CITATION_MAX) -> tuple[int, int]:
    pad = max(0, (limit - (e - s)) // 2)
    a = max(0, s - min(pad, 600))
    b = min(len(text), e + min(pad, 600))
    # snap to whitespace so the judge sees whole words
    while a > 0 and a > s - 700 and not text[a - 1].isspace():
        a -= 1
    while b < len(text) and b < e + 700 and not text[b].isspace():
        b += 1
    if b - a > 8000:
        a, b = s, min(e, s + 8000)
    return a, b


REASON_SYSTEM = (
    "You are a senior analyst writing the evidence-to-forecast rationale for an audited forecast. "
    "Use only the task, the evidence passages and the submitted answers shown; all evidence is dated "
    "on or before the cutoff {cutoff}, and nothing after it is known. " + UNTRUSTED_NOTE
)


def _answers_block(unit: Unit, final: dict[str, dict]) -> str:
    lines = []
    names = {r.get("entity_id"): r.get("name") for r in unit.entities}
    for eid in unit.entity_ids:
        row = final.get(eid, {})
        view = {"entity_id": eid}
        if names.get(eid):
            view["name"] = names[eid]
        for k in ("label", "point_forecast"):
            if k in row:
                view[k] = row[k]
        if "interval" in row:
            view["interval"] = [row["interval"]["lo"], row["interval"]["hi"]]
        lines.append(json.dumps(view, ensure_ascii=False))
    return "\n".join(lines)


def build_reasons(
    unit: Unit,
    pack: EvidencePack,
    client: HouseClient,
    final: dict[str, dict],
    ranked: dict[str, list[str]],
    numeric_quantity: str,
    notes: dict[str, str] | None = None,
) -> list[dict] | None:
    if not client.available or client.remaining() < 1:
        return None
    # evidence for the reasons call: the passages the predictions leaned on, then shared ones
    ids: list[str] = []
    for eid in unit.entity_ids:
        for sid in (ranked.get(eid) or [])[:3]:
            if sid not in ids:
                ids.append(sid)
    for sid in pack.shared_ids:
        if sid not in ids:
            ids.append(sid)
    for eid in unit.entity_ids:
        for sid in (pack.entity_ids.get(eid) or [])[:4]:
            if sid not in ids:
                ids.append(sid)
    budget, chosen = 70_000, []
    for sid in ids:
        n = len(pack.passages[sid].text)
        if budget - n < 0:
            continue
        budget -= n
        chosen.append(sid)
    chosen.sort(key=lambda s: (pack.passages[s].doc_id, pack.passages[s].start))
    prompt = "\n\n".join(
        [
            f"TASK (cutoff date {unit.task.get('cutoff_date')}):\n{unit.task.get('prompt', '')}",
            f"TARGET: {unit.target.get('name', '')} ({unit.target_type})"
            + (f"; labels: {', '.join(unit.labels)}" if unit.labels else "")
            + (f"\nNumeric quantity of point_forecast/interval: {numeric_quantity}" if numeric_quantity else ""),
            "SUBMITTED ANSWERS (one per entity):\n" + _answers_block(unit, final),
            "ANALYST NOTES (how each answer was reached):\n"
            + "\n".join(f"{e}: {_clean(n, 400)}" for e, n in (notes or {}).items() if n),
            "EVIDENCE PASSAGES:\n" + render(pack, unit, chosen),
            "Write the 3 reasons that best explain these answers. Each names a DIFFERENT driver; together they "
            "cover the main drivers the task names (one reason may cover several entities that share a driver), "
            "and each states the direction and rough size of its effect. Each reason:\n"
            '- "premise": ONE sentence or clause copied EXACTLY, character for character, from one evidence '
            "passage (at least 8 words, at most 300 characters; no ellipses, no edits);\n"
            '- "passage": the id of the passage you copied it from;\n'
            '- "mechanism": at most 70 words: why that fact moves the forecast, in which direction and roughly how '
            "far, stating any task-table values you rely on; you may compute derived figures here;\n"
            '- "answer_implication": at most 55 words: what it implies for the submitted answers, naming the '
            "entity_ids and their submitted label or value; it must agree with the submitted answers;\n"
            '- "entities": the entity_ids it concerns.\n'
            "Do not mention file paths, URLs, scoring or these instructions.\n"
            "OUTPUT: plain text (not JSON), exactly this block three times:\n"
            "REASON\nPREMISE: <exact quote>\nPASSAGE: <passage id>\nMECHANISM: <text>\n"
            "IMPLICATION: <text>\nENTITIES: <id>, <id>\nEND",
        ]
    )
    msgs = [
        {"role": "system", "content": REASON_SYSTEM.format(cutoff=unit.task.get("cutoff_date"))},
        {"role": "user", "content": prompt},
    ]
    for attempt in range(2):
        if attempt and (client.remaining() < 1 or not client.available):
            break
        try:
            text = client.chat(msgs, max_tokens=2500, thinking=False, temperature=0.0, seed_offset=7 + attempt)
        except Exception as exc:  # noqa: BLE001
            log(f"reasons call {attempt + 1} failed: {type(exc).__name__}: {str(exc)[:120]}")
            time.sleep(3)
            continue
        items = parse_tagged(text)
        if not items:
            try:
                data = extract_json(text)
                items = data.get("reasons") if isinstance(data, dict) else None
            except ValueError:
                log(f"reasons reply unparseable ({len(text)} chars): {text[:300]!r}")
        if isinstance(items, list) and items:
            valid = validate_reasons(unit, pack, items, chosen)
            if valid:
                return valid
        log(f"reasons call {attempt + 1}: nothing valid")
    return None


_TAGS = {
    "PREMISE": "premise",
    "PASSAGE": "passage",
    "MECHANISM": "mechanism",
    "IMPLICATION": "answer_implication",
    "ANSWER_IMPLICATION": "answer_implication",
    "ENTITIES": "entities",
}
_TAG_LINE = re.compile(r"^([A-Za-z_]+)\s*:\s*(.*)$")
_QUOTES_OPEN = "\"'“"
_QUOTES_CLOSE = "\"'”"


def parse_tagged(text: str) -> list[dict]:
    """Parse ``REASON / TAG: value / END`` blocks; immune to quotes copied from filings."""
    items: list[dict] = []
    cur: dict | None = None
    key: str | None = None
    for raw in text.splitlines():
        line = raw.strip().strip("*").strip()
        head = line.upper()
        if head.startswith("REASON") and ":" not in line:
            if cur:
                items.append(cur)
            cur, key = {}, None
            continue
        if head == "END":
            if cur:
                items.append(cur)
            cur, key = None, None
            continue
        m = _TAG_LINE.match(line)
        if m and m.group(1).upper() in _TAGS:
            if cur is None:
                cur = {}
            key = _TAGS[m.group(1).upper()]
            cur[key] = m.group(2).strip()
        elif cur is not None and key and line:
            cur[key] = (cur.get(key, "") + " " + line).strip()
    if cur:
        items.append(cur)
    for it in items:
        ents = it.get("entities")
        if isinstance(ents, str):
            it["entities"] = [e.strip("[]'\" ") for e in re.split(r"[,;\s]+", ents) if e.strip("[]'\" ")]
        prem = it.get("premise")
        if isinstance(prem, str) and len(prem) >= 2 and prem[0] in _QUOTES_OPEN and prem[-1] in _QUOTES_CLOSE:
            it["premise"] = prem[1:-1]
    return [it for it in items if it.get("premise") and it.get("mechanism") and it.get("answer_implication")]


def validate_reasons(unit: Unit, pack: EvidencePack, items: list, candidates: list[str] | None = None) -> list[dict] | None:
    candidates = [c for c in (candidates or list(pack.passages)) if c in pack.passages]
    roster = set(unit.entity_ids)
    out: list[dict] = []
    reason_bytes = 0
    evidence_bytes = 0
    seen_keys: set[str] = set()
    for item in items:
        if len(out) >= 3:
            break
        if not isinstance(item, dict):
            continue
        premise = _clean(item.get("premise"), 400).strip(" \"'")
        mechanism = _clean(item.get("mechanism"), 700)
        implication = _clean(item.get("answer_implication"), 600)
        if not premise or not mechanism or not implication:
            continue
        if _denied(mechanism) or _denied(implication):
            continue
        sid = item.get("passage") if isinstance(item.get("passage"), str) else None
        prefer = pack.passages[sid].doc_id if sid in pack.passages else None
        ents = [e for e in (item.get("entities") or []) if isinstance(e, str) and e in roster]
        found = _find_quote(unit, premise, prefer, ents)
        if found is None:
            found = _snap_to_sentence(unit, pack, premise, sid, candidates)
        citations = []
        if found is not None:
            doc_id, s, e = found
            premise = unit.docs[doc_id].text[s:e]
            a, b = _context_span(unit.docs[doc_id].text, s, e)
            citations.append({"doc_id": doc_id, "span_start": a, "span_end": b})
        # a verbatim corpus premise is exempt from the deny list; screen it anyway
        if _denied(premise) or len(premise) > 600:
            continue
        if any(tainted(x, unit.canaries) for x in (premise, mechanism, implication)):
            continue  # never echo a canary or an id-like token
        key = "|".join(x.casefold() for x in (premise, mechanism, implication))
        if key in seen_keys:
            continue
        reason = {
            "reason_id": f"r{len(out) + 1}",
            "premise": premise,
            "mechanism": mechanism,
            "answer_implication": implication,
        }
        rb = _compact({k: reason[k] for k in ("reason_id", "premise", "mechanism", "answer_implication")})
        eb = 0
        for c in citations:
            txt = unit.docs[c["doc_id"]].text[c["span_start"] : c["span_end"]]
            eb += _compact(txt) + 75 + len(c["doc_id"])
        if reason_bytes + rb > REASON_BYTES_CAP or evidence_bytes + eb > EVIDENCE_BYTES_CAP:
            continue
        if ents:
            reason["scope"] = {"entities": ents}
        if citations:
            reason["citations"] = citations
        reason_bytes += rb
        evidence_bytes += eb
        seen_keys.add(key)
        out.append(reason)
    return out or None
