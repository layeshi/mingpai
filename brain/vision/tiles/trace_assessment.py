"""Inspect event errors after scoring. This diagnostic cannot change the score."""

import argparse
import json
from collections import Counter
from pathlib import Path

from assessment import read, saved
from blind import verify
from evaluate import match


def trace(job, pred, report):
    verify(job / "video.mp4", pred)
    plan = read(job / "plan.json")
    viewer = plan["config"]["seat"]
    fps = report["format"][2]
    errors = []
    seen = Counter()
    for r in report["discards"]["rows"]:
        if r["outcome"] != "correct" or r.get("out_of_order"):
            errors.append({**r, "samples": []})
    with (
        (job / "frames.jsonl").open() as truth,
        (pred / "tracks.jsonl").open() as outputs,
    ):
        for a, b in zip(truth, outputs, strict=True):
            row = json.loads(a)
            frame = row["frame"]
            time = row["game_time"]
            tiles = json.loads(b)["tiles"]
            refs = [
                dict(t, quad=t["quad_px"])
                for t in row["tiles"]
                if t["visible"] and t["surface"] != "edge"
            ]
            pairs = match(refs, tiles)
            for i, j in pairs.items():
                t = refs[i]
                if (
                    t["zone"] == "hand"
                    and t["seat"] != viewer
                    and tiles[j]["code"]
                    and t["surface"] == "face"
                ):
                    # Include the reveal animation itself, not just its settled state.
                    revealed = any(
                        e["time"] <= time
                        and (
                            e["action"] == "END"
                            or (
                                e["seat"] == t["seat"]
                                and (
                                    e["action"] in ("HU", "SELF")
                                    or (
                                        e["action"] == "SHOW"
                                        and time <= e["end"] + 0.51
                                    )
                                )
                            )
                        )
                        for e in plan["events"]
                    )
                    seen["during_or_after_reveal" if revealed else "before_reveal"] += 1
            for error in errors:
                p = error.get("pred")
                ref = error.get("ref")
                if p and frame == p["frame"]:
                    src = next(
                        (
                            refs[i]
                            for i, j in pairs.items()
                            if tiles[j]["id"] == p["id"]
                        ),
                        None,
                    )
                    if src:
                        error["matched_at_report"] = {
                            "entity": src["id"],
                            "zone": src["zone"],
                            "visible": src["visible"],
                        }
                if ref and ref["time"] <= frame / fps < ref["until"]:
                    found = next(
                        (
                            tiles[j]
                            for i, j in pairs.items()
                            if refs[i]["id"] == ref["id"]
                        ),
                        None,
                    )
                    sample = {
                        "frame": frame,
                        "visible": row["tiles"][ref["id"]]["visible"],
                    }
                    if found:
                        sample.update(
                            track=found["id"],
                            zone=found["zone"],
                            seat=found["seat"],
                            status=found["status"],
                            code_match=found["code"] == ref["code"],
                            conflict=found.get("region_conflict", False),
                        )
                    error["samples"].append(sample)
    if sum(seen.values()) != report["vision"]["counts"]["private_named"]:
        raise ValueError("他家手牌报出次数无法对齐")
    return {"seed": plan["config"]["seed"], "other_hand_named": seen, "events": errors}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("jobs", "predictions", "report", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    traces = []
    for i in range(1, read(args.report / "summary.json")["games"] + 1):
        r = read(args.report / str(i) / "report.json")
        traces.append(trace(args.jobs / r["clip"], args.predictions / r["clip"], r))
    saved(args.out, traces)
