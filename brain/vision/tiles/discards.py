"""One-to-one discard scoring, including time reversals and unidentified observations."""

from collections import Counter

import numpy as np
from scipy.optimize import linear_sum_assignment

WINDOW = 1.5


def visibility(a):
    if a["seen"] >= 2:
        return "visible"
    return "review" if a["partial"] else "unseen"


def difference(ref, event):
    if event["code"] is None or event["seat"] is None:
        return "unknown"
    if event["seat"] != ref["seat"]:
        return "wrong_both" if event["code"] != ref["code"] else "wrong_seat"
    return "correct" if event["code"] == ref["code"] else "wrong_code"


def align(refs, events):
    # Prefer exact pairs, then single-field errors, then other associations.
    # Give each reference its own no-match column even if there are many extras.
    n, m = len(refs), len(events)
    unit = (n + 1) * (WINDOW + 1)
    cost = np.full((n, m + n), unit * unit * 2, dtype=float)
    cost[:, m:] = 0
    for i, a in enumerate(refs):
        for j, e in enumerate(events):
            dt = abs(a["time"] - e["t_ms"] / 1000)
            if dt <= WINDOW:
                kind = difference(a, e)
                bonus = (
                    unit**2
                    if kind == "correct"
                    else unit
                    if kind in ("wrong_code", "wrong_seat")
                    else WINDOW + 0.1
                )
                cost[i, j] = dt - bonus
    return {int(j): int(i) for i, j in zip(*linear_sum_assignment(cost)) if j < m}


def score_discards(refs, events):
    """Order is emission order. Estimated event time only determines eligibility."""
    counts = Counter(
        total=len(refs),
        reported=len(events),
        visible=0,
        review=0,
        unseen=0,
        visible_correct=0,
        visible_missed=0,
        visible_wrong_code=0,
        visible_wrong_seat=0,
        visible_wrong_both=0,
        visible_unknown=0,
        duplicate=0,
        extra=0,
        out_of_order=0,
        unverified_reports=0,
    )
    rows = [
        {
            "ref": a,
            "visibility": visibility(a),
            "outcome": "missed" if visibility(a) == "visible" else "unreported",
        }
        for a in refs
    ]
    # Re-emitting the same track cannot earn a second point on a new throw.
    first = {}
    for j, e in enumerate(events):
        first.setdefault((e["segment"], e["id"]), j)
    candidates = list(first.values())
    matches = {
        candidates[j]: i
        for j, i in align(refs, [events[k] for k in candidates]).items()
    }
    last = -1
    for j, e in enumerate(events):
        if j not in matches:
            dup = any(
                abs(a["time"] - e["t_ms"] / 1000) <= WINDOW
                and difference(a, e) == "correct"
                for a in refs
            )
            dup = dup or first[e["segment"], e["id"]] != j
            reason = "duplicate" if dup else "extra"
            counts[reason] += 1
            rows.append({"pred": e, "outcome": reason})
            continue
        i = matches[j]
        row = rows[i]
        row.update(pred=e, outcome=difference(refs[i], e), out_of_order=i < last)
        if i < last:
            counts["out_of_order"] += 1
        last = max(i, last)
    for r in rows[: len(refs)]:
        v = r["visibility"]
        counts[v] += 1
        counts[v + "_" + r["outcome"]] += 1
        if "pred" in r and v != "visible":
            counts["unverified_reports"] += 1
    return counts, rows
