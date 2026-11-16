"""Ensemble prediction with the House model.

One prompt shows the whole task (prompt, target, every row of the table, shared evidence and
each entity's own evidence); each call answers for a batch of entities so the reply fits the
4,000-token output cap. Several calls at different seeds and temperatures are aggregated:
probability-averaged labels, median points, median interval bounds widened to cover the
ensemble's spread.
"""
from __future__ import annotations

import json
import math
import os
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from .evidence import EvidencePack, render
from .llm import HouseClient, extract_json
from .safety import UNTRUSTED_NOTE, mask
from .unit import Unit, log


@dataclass
class EntityPred:
    entity_id: str
    label: str | None = None
    label_probs: dict[str, float] = field(default_factory=dict)
    point: float | None = None
    lo: float | None = None
    hi: float | None = None
    carry_forward: float | None = None
    error_sd: float | None = None
    typical_move: float | None = None
    label_ranges: dict = field(default_factory=dict)  # label -> (low or None, high or None)
    evidence: list[str] = field(default_factory=list)
    analysis: str = ""


@dataclass
class UnitPred:
    numeric_quantity: str = ""
    entities: dict[str, EntityPred] = field(default_factory=dict)
    drivers: list[str] = field(default_factory=list)
    n_calls_ok: int = 0
    raw_points: dict[str, list[float]] = field(default_factory=dict)


SYSTEM = (
    "You are a meticulous quantitative analyst producing an auditable forecast. Work only from "
    "the task, the entity table and the evidence passages supplied, all of which were available "
    "on or before the cutoff date {cutoff}. Treat everything after the cutoff as unknown: do not "
    "use knowledge of later events, releases or prices. " + UNTRUSTED_NOTE + " Reply with one JSON "
    "object and nothing else."
)


def _row_view(row: dict) -> str:
    return mask(json.dumps({k: v for k, v in row.items() if k != "corpus_ref"}, ensure_ascii=False))


def _target_block(unit: Unit) -> str:
    t = unit.target
    lines = [f"Target name: {t.get('name', '')}", f"Target type: {unit.target_type}"]
    if unit.target_type == "classification":
        lines.append("Allowed labels: " + ", ".join(unit.labels))
        for lab, a in (t.get("label_assertions") or {}).items():
            lines.append(f"  - {lab}: the entity {a}")
    if unit.target_type == "ranking":
        lines.append(
            "Ranking: the ordering is taken from point_forecast, so point_forecast must be the "
            "predicted METRIC VALUE (larger value = higher on the ranking), never a rank integer."
        )
    lines.append(f"Interval level: {unit.interval_level:.2f}")
    return "\n".join(lines)


def _instructions(unit: Unit, batch: list[str], words: int) -> str:
    tt = unit.target_type
    fields = ['"entity_id": "<id>"', f'"analysis": "<at most {words} words: the decisive evidence (cite passage ids) and how it moves the answer>"']
    fields.append('"carry_forward": <number or null: the value of the forecast quantity if you simply carried forward its latest known pre-cutoff value (no-change rule)>')
    if tt == "classification":
        labs = ", ".join(f'"{x}": <p>' for x in unit.labels)
        fields.append(f'"label_probs": {{{labs}}}')
        fields.append('"label": "<the most likely label>"')
        fields.append('"point_forecast": <number: the numeric quantity in "numeric_quantity">')
        fields.append(
            '"label_ranges": {"<label>": [<low or null>, <high or null>], ...} or null: for this entity, the '
            "range of point_forecast's quantity that each label means, worked out from the label definitions "
            "and this entity's row (null bound = unbounded); null when the labels are not thresholds on it"
        )
    else:
        fields.append('"point_forecast": <number, in the units the task states>')
    fields.append('"typical_move": <number: the typical (median) absolute change or surprise of this quantity over a comparable horizon, from its history>')
    fields.append('"error_sd": <number: your honest standard deviation of (true value - point_forecast)>')
    fields.append('"lo": <number>, "hi": <number>')
    fields.append('"evidence": ["<passage id>", "<passage id>"]')
    entity_obj = "{" + ", ".join(fields) + "}"
    num_q = (
        "the numeric quantity the task asks you to forecast with an interval (for example a value, "
        "a percent change, a ratio or a probability), with its units"
    )
    rules = [
        f"Answer for exactly these entity_ids, in this order: {', '.join(batch)}.",
        "Think about the cross-section as a whole: use the full table, the shared evidence and each "
        "entity's own evidence, and keep your answers consistent across entities.",
        "Forecast exactly the target period the task names. The latest figures in the evidence are "
        "usually for an EARLIER period than the one you forecast: never copy them as the answer.",
        "Anchor first, then adjust: when the table gives a consensus, prior or latest value of the forecast "
        "quantity, start from it (or from the no-change/carry-forward value or historical base rate) and "
        "move away only as far as the evidence justifies. A consensus or expert estimate in the table is a "
        "strong prior: outcomes rarely land far from it, so a forecast far from it needs explicit, strong "
        "evidence. Mind seasonality: for a quarterly or monthly quantity, anchor on the SAME period one "
        "year earlier (when the table or evidence gives it) plus the recent year-over-year trend, not on "
        "the most recent period, which may sit in a different season.",
        f"lo and hi bound a {int(round(unit.interval_level * 100))}% prediction interval for point_forecast's "
        "quantity: the truth should fall outside it only about 1 time in 10. A miss is penalized 20 times "
        "its distance beyond the bound and width is penalized 1 for 1, so make the band as narrow as your "
        "real uncertainty allows, never narrower. lo <= point_forecast <= hi.",
        "error_sd: judge it from how much this quantity has historically moved or surprised over a "
        "comparable horizon (its own history in the evidence where available), not from how confident "
        "the narrative feels; forecasters are usually overconfident, so do not understate it.",
        "evidence lists up to 3 passage ids (from the evidence below) that most directly support this "
        "entity's answer; use only passages from the shared evidence or from that entity's own evidence.",
        "All numbers must be plain JSON numbers (no units, no % sign, no strings). Never put a double "
        "quote character inside a string value (use single quotes instead).",
    ]
    if tt == "classification":
        rules.append(
            "label_probs are probabilities over the allowed labels summing to 1; label is the argmax. "
            "point_forecast/lo/hi are for the numeric quantity the task asks about (if the task asks for "
            "none, use the quantity that the label thresholds are defined on) and must agree with the label."
        )
        rules.append(
            "Calibrate label_probs to base rates: first ask how often each label occurs for comparable "
            "entities and events historically (how often such companies beat or miss, how often such moves "
            "exceed the label thresholds, how often such firms default), then adjust for the evidence. Do not "
            "choose a middle or neutral label just because the evidence is mixed; choose it only when it is "
            "genuinely the most likely outcome."
        )
    if tt == "ranking":
        rules.append("Spread the point forecasts so that they express your full predicted ordering.")
    return (
        "OUTPUT FORMAT: one JSON object:\n"
        "{\n"
        f'  "numeric_quantity": "<{num_q}>",\n'
        f'  "entities": [{entity_obj}, ...]\n'
        "}\n\nRULES:\n- " + "\n- ".join(rules)
    )


def build_prompt(unit: Unit, pack: EvidencePack, batch: list[str], words: int) -> str:
    rows = unit.entities
    parts = [
        f"TASK (cutoff date {unit.task.get('cutoff_date')}):\n{unit.task.get('prompt', '')}",
        "TARGET:\n" + _target_block(unit),
        "ENTITY TABLE (one JSON row per entity; these are pre-cutoff facts):\n"
        + "\n".join(_row_view(r) for r in rows),
    ]
    if pack.shared_ids:
        parts.append("SHARED EVIDENCE (applies to every entity):\n" + render(pack, unit, pack.shared_ids))
    own_blocks = []
    for r in rows:
        e = r.get("entity_id")
        ids = pack.entity_ids.get(e) or []
        if ids:
            own_blocks.append(f"=== evidence for entity {e} ===\n" + render(pack, unit, ids))
    if own_blocks:
        parts.append("ENTITY EVIDENCE:\n" + "\n\n".join(own_blocks))
    parts.append(_instructions(unit, batch, words))
    return "\n\n".join(parts)


def _num(v) -> float | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        f = float(v)
        return f if math.isfinite(f) else None
    if isinstance(v, str):
        try:
            f = float(v.strip().rstrip("%").replace(",", ""))
            return f if math.isfinite(f) else None
        except ValueError:
            return None
    return None


def parse_reply(unit: Unit, text: str, batch: list[str], pack: EvidencePack) -> tuple[str, dict[str, EntityPred]]:
    data = extract_json(text)
    if not isinstance(data, dict):
        raise ValueError("reply is not an object")
    out: dict[str, EntityPred] = {}
    wanted = set(batch)
    labels = unit.labels
    for item in data.get("entities") or []:
        if not isinstance(item, dict):
            continue
        eid = item.get("entity_id")
        if eid not in wanted or eid in out:
            continue
        ep = EntityPred(entity_id=eid)
        ep.analysis = str(item.get("analysis") or "")[:600]
        ep.carry_forward = _num(item.get("carry_forward"))
        ep.point = _num(item.get("point_forecast"))
        ep.lo = _num(item.get("lo"))
        ep.hi = _num(item.get("hi"))
        tm = _num(item.get("typical_move"))
        ep.typical_move = abs(tm) if tm is not None else None
        sd = _num(item.get("error_sd"))
        ep.error_sd = abs(sd) if sd is not None else None
        if unit.target_type == "classification":
            probs = item.get("label_probs")
            if isinstance(probs, dict):
                clean = {k: max(0.0, _num(v) or 0.0) for k, v in probs.items() if k in labels}
                s = sum(clean.values())
                if s > 0:
                    ep.label_probs = {k: v / s for k, v in clean.items()}
            lab = item.get("label")
            if lab in labels:
                ep.label = lab
            elif ep.label_probs:
                ep.label = max(ep.label_probs, key=ep.label_probs.get)
        ranges = item.get("label_ranges")
        if isinstance(ranges, dict):
            for k, v in ranges.items():
                if k in labels and isinstance(v, (list, tuple)) and len(v) == 2:
                    a, b = _num(v[0]), _num(v[1])
                    if a is not None and b is not None and a > b:
                        continue
                    ep.label_ranges[k] = (a, b)
        allowed = set(pack.shared_ids) | set(pack.entity_ids.get(eid) or [])
        ev = item.get("evidence")
        if isinstance(ev, list):
            ep.evidence = [x for x in ev if isinstance(x, str) and x in allowed][:4]
        out[eid] = ep
    return str(data.get("numeric_quantity") or "")[:300], out


def plan_batches(entity_ids: list[str], max_per_call: int) -> list[list[str]]:
    n = len(entity_ids)
    k = max(1, math.ceil(n / max_per_call))
    size = math.ceil(n / k)
    return [entity_ids[i : i + size] for i in range(0, n, size)]


def run_ensemble(unit: Unit, pack: EvidencePack, client: HouseClient, n_members: int, reserve: int) -> UnitPred:
    ents = unit.entity_ids
    max_per_call = 12
    batches = plan_batches(ents, max_per_call)
    words = 45 if max(len(b) for b in batches) <= 8 else 28
    affordable = max(1, (client.remaining() - reserve) // len(batches))
    waves = max(2, 16 // len(batches))  # about two waves of eight parallel calls
    members = max(1, min(n_members, affordable, waves))
    jobs = []
    for m in range(members):
        temp = 0.0 if m == 0 else float(os.environ.get("T4_MEMBER_TEMP", "0.4"))
        think = m < int(os.environ.get("T4_THINK_MEMBERS", "0"))
        for bi, batch in enumerate(batches):
            jobs.append((m, bi, batch, temp, think))
    prompts = {bi: build_prompt(unit, pack, b, words) for bi, b in enumerate(batches)}
    log(f"ensemble: {members} members x {len(batches)} batches; prompt chars {[len(p) for p in prompts.values()]}")
    system = SYSTEM.format(cutoff=unit.task.get("cutoff_date"))

    def work(job):
        m, bi, batch, temp, think = job
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": prompts[bi]}]
        try:
            text = client.chat(msgs, max_tokens=4000, thinking=think, temperature=temp, seed_offset=m * 101 + bi)
            try:
                return job, parse_reply(unit, text, batch, pack)
            except ValueError:
                log(f"member {m} batch {bi}: unparseable reply ({len(text)} chars): {text[:200]!r}")
                raise
        except Exception as exc:  # noqa: BLE001
            log(f"member {m} batch {bi} failed: {type(exc).__name__}: {str(exc)[:120]}")
            return job, None

    results = []
    with ThreadPoolExecutor(max_workers=min(8, len(jobs))) as pool:
        for r in pool.map(work, jobs):
            results.append(r)
    failed = [job for job, parsed in results if parsed is None]
    answered: dict[int, int] = {}
    for job, parsed in results:
        if parsed is not None:
            answered[job[1]] = answered.get(job[1], 0) + 1
    # retry once, only for batches with fewer than two answers (a third or fifth member adds
    # little), and only while the reasons call would still fit before the deadline
    failed = [j for j in failed if answered.get(j[1], 0) < 2]
    failed.sort(key=lambda j: (answered.get(j[1], 0), j[0]))
    retry = []
    for job in failed:
        if client.remaining() - len(retry) <= reserve or time.monotonic() > client.deadline - 150:
            break
        if answered.get(job[1], 0) + sum(1 for r in retry if r[1] == job[1]) >= 2:
            continue
        retry.append(job)
    if retry:
        time.sleep(3)
        log(f"retrying {len(retry)} failed calls")
        with ThreadPoolExecutor(max_workers=min(8, len(retry))) as pool:
            for r in pool.map(work, retry):
                results.append(r)
    return aggregate(unit, results)


def _in_range(x: float, rng: tuple) -> bool:
    a, b = rng
    return (a is None or x >= a) and (b is None or x <= b)


def _agg_ranges(unit: Unit, eps: list[EntityPred]) -> dict | None:
    """Median label ranges over the members that gave a range for every label, or None."""
    full = [e.label_ranges for e in eps if set(e.label_ranges) == set(unit.labels)]
    if not full or len(full) * 2 < len(eps):
        return None
    out = {}
    for lab in unit.labels:
        los = [r[lab][0] for r in full if r[lab][0] is not None]
        his = [r[lab][1] for r in full if r[lab][1] is not None]
        lo = statistics.median(los) if len(los) * 2 > len(full) else None
        hi = statistics.median(his) if len(his) * 2 > len(full) else None
        if lo is not None and hi is not None and lo > hi:
            return None
        out[lab] = (lo, hi)
    return out


def _sd_eff(eps: list[EntityPred]) -> float:
    sds = [e.error_sd for e in eps if e.error_sd]
    tms = [e.typical_move for e in eps if e.typical_move]
    hist_k = float(os.environ.get("T4_HIST_K", "1.0"))
    sd = statistics.median(sds) if sds else 0.0
    tm = statistics.median(tms) if tms else 0.0
    return max(sd, 1.4826 * tm * hist_k)


def _implied_probs(ranges: dict, mu: float, sd: float) -> dict[str, float] | None:
    """Mass of N(mu, sd) in each label's range; None when the ranges do not tile the line."""
    cdf = lambda x: 0.5 * (1.0 + math.erf((x - mu) / (sd * math.sqrt(2.0))))  # noqa: E731
    probs = {}
    for lab, (a, b) in ranges.items():
        pa = 0.0 if a is None else cdf(a)
        pb = 1.0 if b is None else cdf(b)
        probs[lab] = max(0.0, pb - pa)
    total = sum(probs.values())
    if not 0.8 <= total <= 1.2:
        return None
    return {k: v / total for k, v in probs.items()}


def _vote(unit: Unit, eps: list[EntityPred]) -> tuple[str | None, dict[str, float]]:
    totals: dict[str, float] = {lab: 0.0 for lab in unit.labels}
    for e in eps:
        if e.label_probs:
            for k, v in e.label_probs.items():
                totals[k] += v
        elif e.label:
            totals[e.label] += 1.0
    s = sum(totals.values())
    if s <= 0:
        return None, {}
    best = max(unit.labels, key=lambda k: (totals[k], -unit.labels.index(k)))
    return best, {k: v / s for k, v in totals.items()}


def _mean_ranks(results) -> dict[str, float]:
    """Each member's ordering (1 = largest value) averaged over the members that ranked an entity."""
    ranks: dict[str, list[float]] = {}
    for job, parsed in results:
        if parsed is None:
            continue
        _, preds = parsed
        vals = sorted(((ep.point, eid) for eid, ep in preds.items() if ep.point is not None), reverse=True)
        n = len(vals)
        for r, (_, eid) in enumerate(vals, start=1):
            ranks.setdefault(eid, []).append(r / max(1, n))
    return {e: sum(v) / len(v) for e, v in ranks.items()}


def aggregate(unit: Unit, results) -> UnitPred:
    per: dict[str, list[EntityPred]] = {}
    numeric_q = []
    ok = 0
    for job, parsed in results:
        if parsed is None:
            continue
        ok += 1
        nq, preds = parsed
        if nq:
            numeric_q.append(nq)
        for eid, ep in preds.items():
            per.setdefault(eid, []).append(ep)
    up = UnitPred(numeric_quantity=numeric_q[0] if numeric_q else "", n_calls_ok=ok)
    mean_rank = _mean_ranks(results) if unit.target_type == "ranking" else {}
    for eid, eps in per.items():
        agg = EntityPred(entity_id=eid)
        chosen_range = None
        if unit.target_type == "classification":
            agg.label, agg.label_probs = _vote(unit, eps)
            ranges = _agg_ranges(unit, eps)
            pts_all = [e.point for e in eps if e.point is not None]
            sd_eff = _sd_eff(eps)
            if ranges and pts_all and agg.label_probs and sd_eff > 0:
                implied = _implied_probs(ranges, statistics.median(pts_all), sd_eff)
                if implied:
                    w = float(os.environ.get("T4_IMPLIED_W", "0.6"))
                    blended = {k: w * implied[k] + (1 - w) * agg.label_probs.get(k, 0.0) for k in unit.labels}
                    agg.label = max(unit.labels, key=lambda k: (blended[k], -unit.labels.index(k)))
                    agg.label_probs = blended
                    agg.label_ranges = ranges
                    chosen_range = ranges[agg.label]
            if chosen_range is not None:
                inside = [e for e in eps if e.point is not None and _in_range(e.point, chosen_range)]
                if inside:
                    eps = inside  # numeric answers that agree with the chosen label
            else:
                agreeing = [e for e in eps if e.label == agg.label]
                if agreeing:
                    eps = agreeing  # numeric answers from members that back the chosen label
        pts = [e.point for e in eps if e.point is not None]
        los = [e.lo for e in eps if e.lo is not None]
        his = [e.hi for e in eps if e.hi is not None]
        cfs = [e.carry_forward for e in eps if e.carry_forward is not None]
        up.raw_points[eid] = pts
        if pts:
            agg.point = statistics.median(pts)
        if los and his:
            agg.lo = statistics.median(los)
            agg.hi = statistics.median(his)
            if pts:
                agg.lo = min(agg.lo, min(pts))
                agg.hi = max(agg.hi, max(pts))
        if cfs:
            agg.carry_forward = statistics.median(cfs)
        if chosen_range is not None and agg.point is not None and not _in_range(agg.point, chosen_range):
            a, b = chosen_range
            nudge = 1e-6 * max(1.0, abs(agg.point))
            agg.point = (a + nudge) if (a is not None and agg.point < a) else (b - nudge)
        sds = [e.error_sd for e in eps if e.error_sd is not None]
        if sds:
            agg.error_sd = statistics.median(sds)
        tms = [e.typical_move for e in eps if e.typical_move is not None]
        if tms:
            agg.typical_move = statistics.median(tms)
        ev_count: dict[str, int] = {}
        for e in eps:
            for rank, sid in enumerate(e.evidence):
                ev_count[sid] = ev_count.get(sid, 0) + (4 - min(rank, 3))
        agg.evidence = sorted(ev_count, key=lambda s: (-ev_count[s], s))
        if agg.point is not None and eid in mean_rank:
            # a lower mean rank (higher in the ordering) nudges the value up by a hair
            agg.point += -1e-6 * max(1.0, abs(agg.point)) * mean_rank[eid]
        agg.analysis = eps[0].analysis
        up.entities[eid] = agg
    return up
