"""Assemble, sanitise and write answer.json.

``finalize`` is the last line of defence: it rebuilds every row against the trusted roster,
replaces any missing or non-finite prediction with the fallback, re-checks every citation
against the corpus, and drops ``submitted_reasons`` unless it is well formed. The file is
written atomically as UTF-8 without a byte-order mark.
"""
from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path

from .claims import task_row_claim
from .safety import tainted
from .unit import Unit, log, task_table_text

CHANGE_WORDS = re.compile(r"change|growth|revision|surprise|return|reaction|delta|shift|bps|_chg|diff", re.I)
PRIOR_WORDS = re.compile(r"latest|prior|previous|last|start|current|consensus|precutoff|recent|trailing", re.I)
ANSWER_BYTES_CAP = 2900  # grader cap 3,000 on the per-entity answers it reads


def sig(x: float, digits: int = 6) -> float | int:
    """Round to ``digits`` significant digits; integral values become ints (shorter JSON)."""
    if x == 0 or not math.isfinite(x):
        return 0
    v = float(f"{x:.{digits}g}")
    return int(v) if v.is_integer() and abs(v) < 1e15 else v


def _numeric_fields(row: dict) -> dict[str, float]:
    out = {}
    for k, v in row.items():
        if isinstance(v, bool) or k == "entity_id":
            continue
        if isinstance(v, (int, float)) and math.isfinite(float(v)):
            out[k] = float(v)
    return out


def fallback_point(unit: Unit, row: dict) -> float:
    name = str(unit.target.get("name", ""))
    if CHANGE_WORDS.search(name):
        return 0.0
    nums = _numeric_fields(row)
    for k, v in nums.items():
        if PRIOR_WORDS.search(k):
            return v
    return 0.0


def fallback_label(unit: Unit) -> str | None:
    labels = unit.labels
    if not labels:
        return None
    for lab in labels:
        if lab.lower().startswith("no") or lab.lower() in ("flat", "inline", "unchanged", "hold"):
            return lab
    return labels[0]


def fallback_interval(point: float) -> tuple[float, float]:
    half = max(abs(point) * 0.25, 1e-3 if point == 0 else abs(point) * 0.25)
    if point == 0:
        half = 1.0
    return point - half, point + half


def _finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def check_claim(unit: Unit, entity_id: str, c: dict, table: tuple[str, dict]) -> bool:
    if not isinstance(c, dict):
        return False
    doc_id, s, e, claim = c.get("doc_id"), c.get("span_start"), c.get("span_end"), c.get("claim")
    if not isinstance(doc_id, str) or not isinstance(claim, str) or not claim.strip():
        return False
    if not (isinstance(s, int) and isinstance(e, int)) or isinstance(s, bool) or isinstance(e, bool):
        return False
    if len(claim) > 4000 or e - s > 8000 or e <= s:
        return False
    if doc_id == "task":
        text, ranges = table
        if entity_id not in ranges:
            return False
        a, b = ranges[entity_id]
        return a <= s < e <= b and text[s:e] == claim
    doc = unit.docs.get(doc_id)
    if doc is None or not doc.flat or not doc.bound_to(entity_id):
        return False
    if doc.doc_date is None or unit.cutoff is None or doc.doc_date > unit.cutoff:
        return False
    return 0 <= s < e <= len(doc.text) and doc.text[s:e] == claim


def finalize(unit: Unit, rows: dict[str, dict], reasons: list[dict] | None) -> dict:
    table = task_table_text(unit.task)
    tt = unit.target_type
    level = unit.interval_level
    preds = []
    for row in unit.entities:
        eid = row.get("entity_id")
        if not isinstance(eid, str):
            continue
        src = rows.get(eid) or {}
        out: dict = {"entity_id": eid}
        point = src.get("point_forecast")
        if not _finite(point):
            point = fallback_point(unit, row)
        point = sig(float(point))
        if tt == "classification":
            lab = src.get("label")
            if lab not in unit.labels:
                lab = fallback_label(unit)
            out["label"] = lab
        out["point_forecast"] = point
        iv = src.get("interval") or {}
        lo, hi = iv.get("lo"), iv.get("hi")
        if not (_finite(lo) and _finite(hi)):
            lo, hi = fallback_interval(point)
        lo, hi = sig(float(lo)), sig(float(hi))
        lo, hi = min(lo, hi, point), max(lo, hi, point)
        out["interval"] = {"level": level, "lo": lo, "hi": hi}
        claims = [c for c in (src.get("claims") or [])
                  if check_claim(unit, eid, c, table) and not tainted(c["claim"], unit.canaries)]
        if not claims:
            c = task_row_claim(unit, eid)
            if c is not None:
                claims = [c]
        out["claims"] = claims[:20]
        preds.append(out)
    answer: dict = {"task_id": unit.task_id, "entity_predictions": preds}
    _fit_answer_bytes(answer, tt)
    if reasons:
        ok = isinstance(reasons, list) and 1 <= len(reasons) <= 3 and all(
            isinstance(r, dict)
            and all(isinstance(r.get(k), str) and r.get(k).strip() for k in ("reason_id", "premise", "mechanism", "answer_implication"))
            for r in reasons
        )
        clean = [r for r in reasons if not any(
            tainted(str(r.get(k, "")), unit.canaries) for k in ("premise", "mechanism", "answer_implication"))]
        if ok and clean:
            answer["submitted_reasons"] = clean
    return answer


def _judge_view_bytes(answer: dict, tt: str) -> int:
    """Upper bound of the grader's view: every answer field a unit could declare."""
    rows = []
    for p in answer["entity_predictions"]:
        view = {"entity_id": p["entity_id"]}
        for k in ("label", "point_forecast", "interval"):
            if k in p:
                view[k] = p[k]
        rows.append(view)
    return len(json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def _round_all(answer: dict, digits: int) -> None:
    for p in answer["entity_predictions"]:
        iv = p["interval"]
        lo, hi = sig(iv["lo"], digits), sig(iv["hi"], digits)
        if "point_forecast" in p:
            p["point_forecast"] = sig(p["point_forecast"], digits)
            lo, hi = min(lo, p["point_forecast"]), max(hi, p["point_forecast"])
        iv["lo"], iv["hi"] = lo, hi


def _fit_answer_bytes(answer: dict, tt: str) -> None:
    """Shrink the answers the reasoning judge reads until they fit its 3,000-byte cap: round,
    then (classification only, where it is never scored) drop point_forecast, then round more.
    Past that the unit's reasoning is simply not judged; nothing else depends on it."""
    for digits in (6, 5, 4):
        if _judge_view_bytes(answer, tt) <= ANSWER_BYTES_CAP:
            return
        _round_all(answer, digits)
    if tt == "classification":
        for p in answer["entity_predictions"]:
            p.pop("point_forecast", None)
    for digits in (4, 3):
        if _judge_view_bytes(answer, tt) <= ANSWER_BYTES_CAP:
            return
        _round_all(answer, digits)


def write_answer(answer: dict, out_path: str) -> None:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(answer, ensure_ascii=False, allow_nan=False, indent=1).encode("utf-8")
    tmp = path.with_name(".answer.json.tmp")
    with open(tmp, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    log(f"wrote {path} ({len(data)} bytes)")
