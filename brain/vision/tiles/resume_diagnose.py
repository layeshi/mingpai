"""Post-score diagnostics of visibility, localization and actual complete hands."""

import argparse
import gzip
import json
import math
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from assessment import read, saved
from evaluate import match
from resume_score import jobs, signals_for


def opening(path):
    return path.open("rb") if path.exists() else gzip.open(str(path) + ".gz")


def diagnose(job, signals, g, version):
    p = read(job / "plan.json")
    viewer = p["config"]["seat"]
    windows = []
    frames = set()
    prior = None
    for event in p["events"]:
        if event["seat"] != viewer:
            continue
        if (
            event["action"] == "PLAY"
            and prior
            and prior["action"] in ("DRAW", "PENG", "CHI")
        ):
            start = math.ceil(prior["time"] * 5)
            end = math.ceil(event["time"] * 5) - 1
            windows.append((prior, start, end))
            frames.update(range(max(0, start - 15), end + 1))
        prior = event
    with opening(job / "frames.jsonl") as src:
        labels = {
            i: json.loads(line)["tiles"] for i, line in enumerate(src) if i in frames
        }
    observed = {i: json.loads(line) for i, line in enumerate(signals) if i in frames}

    def held(n):
        return {
            t["id"]: t["code"]
            for t in labels[n]
            if t["seat"] == viewer and t["zone"] == "hand"
        }

    def remembered(n):
        return Counter(
            t["code"]
            for t in observed[n]["memory"]["items"]
            if t["zone"] == "hand" and t["seat"] == 0
        )

    def ready(n):
        return observed[n]["memory"]["turn"]["state"] == "ready"

    results = []
    for event, start, end in windows:
        remaining = held(end)
        target = Counter(remaining.values())
        span = range(start, end + 1)
        turn = next(t[version] for t in g["turns"] if t["frame"] == end)
        known = [i for i in span if remembered(i) == target]
        complete = [i for i in known if ready(i)]
        d = {
            "seed": g["seed"],
            "group": g["group"],
            "frame": end,
            "action": event["action"],
            "start": start,
            "version": version,
            "valid": turn["ok"],
            "status": turn["status"],
            "matching": known,
            "complete": complete,
        }
        if d["action"] != "DRAW":
            before = held(start - 1)
            consumed = sorted(set(event["tiles"]) & before.keys())
            d.update(
                consumed=len(consumed),
                rest_matches={k: v for k, v in before.items() if k not in consumed}
                == remaining,
                before=[
                    i
                    for i in range(max(0, start - 15), start)
                    if remembered(i) == Counter(before.values())
                ],
                missing=list((target - remembered(end)).elements()),
                excess=list((remembered(end) - target).elements()),
            )
        else:
            tid = event["tiles"][0]
            detail = []
            for i in span:
                tiles = labels[i]
                pos = next(j for j, t in enumerate(tiles) if t["id"] == tid)
                t = tiles[pos]
                if t["surface"] != "face" or not t["visible"]:
                    continue
                seen = observed[i]["tiles"]
                links = match([{"quad": u["quad_px"]} for u in tiles], seen)
                box = seen[links[pos]] if pos in links else None
                clear = (
                    t["visible"] >= 64
                    and cv2.contourArea(np.float32(t["quad_px"])) >= 320
                )
                correct = box is not None and box.get("code") == t["code"]
                assigned = correct and box["zone"] == "hand" and box["seat"] == 0
                remembered_id = bool(
                    assigned
                    and any(
                        u["id"] == box["id"]
                        and u["code"] == t["code"]
                        and u["zone"] == "hand"
                        and u["seat"] == 0
                        for u in observed[i]["memory"]["items"]
                    )
                )
                detail.append(
                    {
                        "frame": i,
                        "clear": clear,
                        "detected": box is not None,
                        "read": correct,
                        "assigned": assigned,
                        "in_memory": remembered_id,
                        "state": box.get("state") if box else None,
                        "code": box.get("code") if box else None,
                    }
                )
            d.update(draw=event["code"], observations=detail)
        results.append(d)
    return results


def counts(rows):
    draws = [d for d in rows if d["action"] == "DRAW"]

    def stats(values):
        return {
            "draws": len(values),
            "visible": sum(bool(d["observations"]) for d in values),
            **{
                k: sum(any(x[k] for x in d["observations"]) for d in values)
                for k in ("clear", "detected", "read", "assigned", "in_memory")
            },
            "complete": sum(bool(d["complete"]) for d in values),
            "valid": sum(d["valid"] for d in values),
        }

    return {
        "all": stats(draws),
        "visible": stats([d for d in draws if d["observations"]]),
        "clear": stats(
            [d for d in draws if any(o["clear"] for o in d["observations"])]
        ),
        "read": stats([d for d in draws if any(o["read"] for o in d["observations"])]),
        "unseen": stats([d for d in draws if not d["observations"]]),
    }


def run(folder, out, blind=False):
    results = []
    games = {g["seed"]: g for g in read(folder / "games.json")}
    if blind:
        from resume_blind import guard, verify

        root = folder.parent
        if read(root / "sealed-predictions.json") != verify(root, guard(root)):
            raise ValueError("封存记录不符")
        for g in games.values():
            for v, k in (("v183", "resume"), ("v19", "joint")):
                with gzip.open(root / "sealed" / g["clip"] / (v + ".tracks.gz")) as src:
                    results.extend(diagnose(root / g["batch"] / g["clip"], src, g, k))
    else:
        for item in jobs():
            signals, job = signals_for(item)
            results.extend(
                diagnose(job, signals.splitlines(), games[item[1]["seed"]], "resume")
            )
    table = {
        v: {
            k: counts([r for r in results if r["version"] == v and r["group"] == k])
            for k in ("regular", "stress")
        }
        for v in sorted({r["version"] for r in results})
    }
    if not blind:
        assert table["resume"]["regular"]["all"]["draws"] == 352
    saved(out, table)
    out.with_suffix(".json.gz").write_bytes(
        gzip.compress(
            json.dumps(results, ensure_ascii=False, separators=(",", ":")).encode(),
            mtime=0,
        )
    )
    print(table)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--blind", action="store_true")
    run(**vars(cli.parse_args()))
