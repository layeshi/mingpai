"""Only complete walls enter descriptive paired estimates."""

import random
from collections import Counter
from statistics import fmean

from engine import divergence


def estimate(deltas):
    if not deltas:
        return {"mean": None, "ci": None, "verdict": "暂无完整牌墙"}
    mean = fmean(deltas)
    if len(deltas) < 2:
        return {"mean": mean, "ci": None, "verdict": "仅一副独立牌墙，无法估计区间"}
    rng = random.Random(17)
    samples = sorted(fmean(rng.choices(deltas, k=len(deltas))) for _ in range(2000))
    low, high = samples[49], samples[1949]
    verdict = (
        "区间包含零，提升证据不足"
        if low <= 0 <= high
        else ("候选得分较高" if low > 0 else "候选得分较低")
    )
    return {"mean": mean, "ci": [low, high], "verdict": verdict}


def report(cfg, jobs, records):
    walls = []
    complete = []
    pairs = []
    partial = failed = pending = 0
    for g in range(cfg["count"]):
        group = jobs[g * cfg["mode"] * 2 : (g + 1) * cfg["mode"] * 2]
        done = [records.get(j["id"]) for j in group]
        ok = [r for r in done if r and r["status"] == "ok"]
        if len(ok) == len(group):
            delta = fmean(r["score"] * (-1 if i % 2 else 1) for i, r in enumerate(ok)) * 2
            complete.extend(group)
            walls.append({"group": g, "delta": delta})
        elif not any(done):
            pending += 1
        elif any(r and r["status"] != "ok" for r in done):
            failed += 1
        else:
            partial += 1
        for i in range(0, len(group), 2):
            a, b = done[i : i + 2]
            if not a and not b:
                continue
            j = group[i]
            good = a and b and a["status"] == b["status"] == "ok"
            pairs.append(
                {
                    "pair": j["pair"],
                    "seat": j["seat"],
                    "group": g,
                    "scores": [r.get("score") if r else None for r in (a, b)],
                    "delta": a["score"] - b["score"] if good else None,
                    "first": divergence(a["actions"], b["actions"]) if good else None,
                    "errors": [r.get("error") if r else "等待运行" for r in (a, b)],
                }
            )
    sides = []
    for side in (0, 1):
        matched = [j for j in complete if j["side"] == side]

        def metrics(rows):
            if not rows:
                return {"n": 0, "net": None, "rank": None, "win": None, "loss": None}
            return {
                "n": len(rows),
                "net": fmean(records[j["id"]]["score"] for j in rows),
                "rank": fmean(records[j["id"]]["rank"] for j in rows),
                "win": fmean(records[j["id"]]["winner"] == j["seat"] for j in rows),
                "loss": fmean(records[j["id"]]["payer"] == j["seat"] for j in rows),
            }

        by_opponent = []
        for k, version in enumerate(cfg["opponents"], 1):
            margins = [
                records[j["id"]]["score"] - records[j["id"]]["scores"][j["layout"].index(k)]
                for j in matched
            ]
            by_opponent.append({"version": version, "margin": fmean(margins) if margins else None})
        attempts = [records[j["id"]] for j in jobs if j["side"] == side and j["id"] in records]
        sides.append(
            dict(
                **metrics(matched),
                opponents=by_opponent,
                seats=[metrics([j for j in matched if j["seat"] == s]) for s in range(4)],
                seconds=sum(r["elapsed"] for r in attempts),
                timeouts=sum(r.get("timeout", 0) for r in attempts),
                failures=sum(r["status"] != "ok" for r in attempts),
            )
        )
    return dict(
        **estimate([w["delta"] for w in walls]),
        walls=walls,
        complete=len(walls),
        pending=pending,
        partial=partial,
        failed=failed,
        done=len(records),
        sides=sides,
        pairs=pairs,
        counts=dict(Counter(r["status"] for r in records.values())),
    )
