"""Summarise errors at the existing checkpoints, without changing the score."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median


def intervals(report):
    fps = report["format"][2]
    positions = report["state"]["positions"]
    totals = report["state"]["counts"]
    if (
        len(positions) != totals["checkpoints"]
        or sum(p["counts"]["exact"] for p in positions) != totals["exact"]
    ):
        raise ValueError("错误分段前后检查点不一致")
    runs = []
    current = None
    causes = Counter()
    for p in positions:
        f = p["frame"]
        counts = p["counts"]
        if counts["exact"]:
            if current:
                current["next_correct"] = f
                current["seconds_to_next_correct"] = round(
                    (f - current["start"]) / fps, 3
                )
                current = None
            continue
        regions = [
            z
            for z in ("hand", "river", "meld")
            if counts[z + "_excess"] or counts[z + "_missing"]
        ]
        if not regions:
            raise ValueError("局面错误却没有缺失或多记")
        causes[regions[0] if len(regions) == 1 else "multiple"] += 1
        if current is None:
            current = {
                "start": f,
                "action": p["action"],
                "regions": regions,
                "points": 0,
                "next_correct": None,
                "seconds_to_next_correct": None,
            }
            runs.append(current)
        current["points"] += 1
        current["last_error"] = f
    return {
        "seed": report["seed"],
        "rule": report["rule"],
        "exact": totals["exact"],
        "checkpoints": totals["checkpoints"],
        "errors": causes,
        "runs": runs,
    }


def aggregate(rows):
    by_zone = Counter()
    first = Counter()
    waits = []
    pending = 0
    for r in rows:
        by_zone.update(r["errors"])
        for run in r["runs"]:
            first[run["action"]] += 1
            if run["next_correct"] is not None:
                waits.append(run["seconds_to_next_correct"])
            else:
                pending += 1
    return {
        "games": len(rows),
        "perfect": sum(not r["runs"] for r in rows),
        "errors_by_region": by_zone,
        "first_observed_after": first,
        "resolved": len(waits),
        "median_seconds": median(waits) if waits else None,
        "max_seconds": max(waits, default=None),
        "unresolved_at_last_checkpoint": pending,
        "rounds": rows,
    }


def report(folder):
    saved = {}
    for name in ("baseline", "current"):
        data = [
            json.loads(p.read_text()) for p in sorted(folder.glob(name + "-??-*.json"))
        ]
        if len(data) != 8 or any(r["development"] or not r["full"] for r in data):
            raise ValueError("预期八盘独立整局")
        sources = [
            (
                r["wall"],
                r["format"],
                [(v["frame"], v["action"]) for v in r["state"]["positions"]],
            )
            for r in data
        ]
        if name == "baseline":
            prior = sources
        elif prior != sources:
            raise ValueError("两版检查点不符")
        rows = [intervals(r) for r in data]
        saved[name] = aggregate(rows)
    return saved


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("evidence", type=Path, help="已完成常规和专项组评分的证据目录")
    a = p.parse_args()
    for folder in (a.evidence, a.evidence / "stress"):
        result = report(folder)
        (folder / "recovery.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n"
        )
        print(
            folder,
            {
                k: {key: z for key, z in v.items() if key != "rounds"}
                for k, v in result.items()
            },
        )
