"""Compare V20 on already-opened observations. The model never sees reference files."""

import argparse
import gzip
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from assessment import check_meta
from resume_score import jobs, signals_for
from round_metrics import bag, checkpoints, score_state, side
from v20_replay import replay


def evaluate(job, estimate, previous):
    plan, spec, events, _wall, full = check_meta(job)
    assert full
    points = checkpoints(events, spec["format"][2], spec["frames"])
    path = job / "frames.jsonl"
    viewer = plan["config"]["seat"]
    totals = {v: Counter() for v in ("previous", "causal", "offline", "fusion")}
    with path.open("rb") if path.exists() else gzip.open(str(path) + ".gz") as f:
        for n, line in enumerate(f):
            if n not in points:
                continue
            truth = bag(
                dict(t, seat=side(t["seat"], viewer)) for t in json.loads(line)["tiles"]
            )
            totals["previous"].update(score_state(truth, previous[n]))
            for v in ("causal", "offline", "fusion"):
                s = estimate[v][n]
                assert s["frame"] == n and s["offline"] == (v == "offline")
                totals[v].update(score_state(truth, bag(s["items"])))
    assert totals["previous"]["checkpoints"] == len(points)
    return totals


def game(pair):
    item, out = pair
    signals, job = signals_for(item)
    estimate = replay(json.loads(l) for l in signals.splitlines())
    previous = [bag(json.loads(l)["memory"]["items"]) for l in signals.splitlines()]
    totals = evaluate(job, estimate, previous)
    seed = item[1]["seed"]
    d = {k: estimate[k] for k in ("audit", "after", "planes", "changed")}
    d["evidence"] = [
        g
        for x in estimate["fusion"]
        for g in x["warnings"] + x["proposals"]
        if x["frame"] == g["frame"]
    ]
    d.update(
        seed=seed,
        batch=item[0],
        group="stress" if item[1]["group"] == "stress" else "regular",
        metrics=totals,
    )
    (out / (str(seed) + ".json")).write_text(json.dumps(d, indent=2) + "\n")
    print(seed, d["audit"]["frames"], [x["exact"] for x in totals.values()], flush=True)
    return d


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--batch", choices=["holdout", "all"], default="all")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    selected = [
        (item, args.output) for item in jobs() if args.batch in (item[0], "all")
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        summary = list(pool.map(game, selected))
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
