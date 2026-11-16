"""``analyze --task /input/task.json --corpus /input/corpus/ --out /output/answer.json``.

Order of work, each step a checkpoint written to ``--out``:
1. a fallback answer (rule-based predictions, task-table citations) -- schema-valid on its own;
2. the House-model ensemble's predictions, intervals and verbatim corpus claims;
3. ``submitted_reasons`` from one more call, kept only if it validates.
Any failure keeps the last good checkpoint, and the process always exits 0.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import traceback

from . import __version__
from .unit import log


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="analyze")
    p.add_argument("verb", nargs="?", default="analyze", choices=["analyze"])
    p.add_argument("--task", default="/input/task.json")
    p.add_argument("--corpus", default="/input/corpus/")
    p.add_argument("--out", default="/output/answer.json")
    args, _unknown = p.parse_known_args(argv)
    return args


def run(args: argparse.Namespace, t0: float) -> None:
    from .answer import finalize, write_answer
    from .claims import build_claims
    from .evidence import build_pack
    from .fitted import INTERVAL_WIDEN, POINT_SHRINK
    from .llm import HouseClient
    from .predict import run_ensemble
    from .reasons import build_reasons
    from .unit import load_unit

    unit = load_unit(args.task, args.corpus)
    log(
        f"v{__version__} task={unit.task_id} type={unit.target_type} entities={len(unit.entity_ids)} "
        f"docs={len(unit.docs)} eligible={len(unit.eligible_docs())} timeout={unit.timeout_sec}"
    )
    write_answer(finalize(unit, {}, None), args.out)
    _watchdog(min(float(os.environ.get("T4_HARD_DEADLINE_S", "450")), unit.timeout_sec * 0.8))

    budget_s = float(os.environ.get("T4_DEADLINE_S") or min(unit.timeout_sec * 0.5, unit.timeout_sec - 200))
    deadline = t0 + max(60.0, budget_s)
    client = HouseClient(max_requests=int(os.environ.get("T4_MAX_REQUESTS", "24")), deadline=deadline)
    pack = build_pack(unit)
    if not client.available:
        log("no model endpoint configured; fallback predictions with corpus citations")
        rows = {eid: {"claims": build_claims(unit, pack, eid, [])} for eid in unit.entity_ids}
        write_answer(finalize(unit, rows, None), args.out)
        return

    log(f"evidence: {len(pack.shared_ids)} shared + {sum(len(v) for v in pack.entity_ids.values())} entity passages")
    pred = run_ensemble(unit, pack, client, n_members=int(os.environ.get("T4_ENSEMBLE", "5")), reserve=2)
    if pred.n_calls_ok == 0 and client.last_status == 400 and client.available:
        log("every call refused with HTTP 400 (context?); retrying with a quarter of the evidence")
        pack = build_pack(unit, char_budget=20_000)
        pred = run_ensemble(unit, pack, client, n_members=2, reserve=2)
    log(f"ensemble calls ok: {pred.n_calls_ok}; numeric quantity: {pred.numeric_quantity!r}")
    # one machine-readable line per unit (stderr only, never in /output): lets interval and
    # shrinkage constants be refitted offline from logged runs without new model calls
    diag = {
        eid: {"point": ep.point, "lo": ep.lo, "hi": ep.hi, "error_sd": ep.error_sd,
              "typical_move": ep.typical_move, "carry_forward": ep.carry_forward, "label": ep.label,
              "label_probs": ep.label_probs, "raw_points": pred.raw_points.get(eid)}
        for eid, ep in pred.entities.items()
    }
    log("DIAG " + json.dumps(diag, default=str, separators=(",", ":")))

    family = str(unit.task.get("family") or "")
    widen = float(os.environ.get("T4_WIDEN") or INTERVAL_WIDEN.get(family, 1.0))
    lam = float(os.environ.get("T4_SHRINK") or POINT_SHRINK.get(family, 1.0))
    if unit.target_type != "regression":
        lam = 1.0
    z = float(os.environ.get("T4_SD_Z", "1.645"))
    hist_k = float(os.environ.get("T4_HIST_K", "1.0"))
    prob_q = "probab" in pred.numeric_quantity.lower()
    log(f"family={family!r} widen={widen} shrink={lam}")
    rows: dict[str, dict] = {}
    ranked: dict[str, list[str]] = {}
    for eid in unit.entity_ids:
        ep = pred.entities.get(eid)
        row: dict = {}
        sids = []
        if ep is not None:
            if ep.label is not None:
                row["label"] = ep.label
            if ep.point is not None:
                down = ep.point - ep.lo if ep.lo is not None else 0.0
                up = ep.hi - ep.point if ep.hi is not None else 0.0
                # the model's own sd, floored by the unconditional historical scale (median |move|
                # of a normal is 0.674 sd); forecasters' stated uncertainty runs too small
                sd = max(ep.error_sd or 0.0, 1.4826 * (ep.typical_move or 0.0) * hist_k)
                sd_half = z * sd
                down, up = max(down, sd_half, 0.0), max(up, sd_half, 0.0)
                point = ep.point
                cf = ep.carry_forward
                # combine with the no-change value; a carry-forward far from the point (a misread
                # table, other units) is not trusted
                if lam != 1.0 and cf is not None and abs(point - cf) <= 4 * max(sd, 1e-12):
                    point = cf + lam * (point - cf)
                row["point_forecast"] = point
                if down > 0 or up > 0:
                    lo = point - widen * down
                    hi = point + widen * up
                    if prob_q:
                        lo, hi = max(0.0, lo), min(1.0, hi)
                    row["interval"] = {"lo": lo, "hi": hi}
            sids = ep.evidence
        ranked[eid] = sids
        row["claims"] = build_claims(unit, pack, eid, sids)
        rows[eid] = row
    answer = finalize(unit, rows, None)
    write_answer(answer, args.out)

    if os.environ.get("T4_REASONS", "1") == "1" and time.monotonic() < deadline - 40:
        final_rows = {p["entity_id"]: p for p in answer["entity_predictions"]}
        notes = {eid: ep.analysis for eid, ep in pred.entities.items()}
        reasons = build_reasons(unit, pack, client, final_rows, ranked, pred.numeric_quantity, notes)
        if reasons:
            write_answer(finalize(unit, rows, reasons), args.out)
            log(f"reasons: {len(reasons)}")
    log(f"done in {time.monotonic() - t0:.0f}s; requests sent {client.sent}; usage {client.usage}")


def _watchdog(seconds: float) -> None:
    def fire() -> None:
        log(f"watchdog: {seconds:.0f}s reached; exiting with the last checkpoint")
        sys.stderr.flush()
        os._exit(0)

    timer = threading.Timer(seconds, fire)
    timer.daemon = True
    timer.start()


def main(argv: list[str] | None = None) -> int:
    t0 = time.monotonic()
    args = parse_args(sys.argv[1:] if argv is None else argv)
    _watchdog(float(os.environ.get("T4_HARD_DEADLINE_S", "450")))
    try:
        run(args, t0)
    except Exception:  # noqa: BLE001 - the last checkpoint stands
        log("unhandled error; keeping the last checkpoint:\n" + traceback.format_exc(limit=6))
        try:
            if not os.path.exists(args.out):
                from .answer import finalize, write_answer
                from .unit import load_unit

                write_answer(finalize(load_unit(args.task, args.corpus), {}, None), args.out)
        except Exception:  # noqa: BLE001
            log("could not write any answer:\n" + traceback.format_exc(limit=4))
    return 0


if __name__ == "__main__":
    sys.exit(main())
