"""Post-hoc verification of early claims, relocated evidence and exchange recovery."""

import argparse
import json
from collections import Counter
from pathlib import Path

from assessment import read, saved
from blind import digest, verify
from evaluate import match
from round_metrics import bag, side


def scores(report):
    """Keep the V06 checkpoints and the exact claimed copies and source count."""
    counts = Counter()
    for c in report["state"]["claims"]:
        counts["calls"] += 1
        counts["source_visible"] += int(c["source_observed"])
        counts["no_extra"] += int(c["extra_in_river"] == 0)
        counts["complete"] += int(c["meld_complete"])
        counts["both"] += int(c["meld_complete"] and c["extra_in_river"] == 0)
    for p in report["state"]["positions"]:
        if p["action"] == "SWAP":
            counts["exchanges"] += 1
            counts["hand_exact"] += p["counts"].get("hand_exact", 0)
            counts["hand_excess"] += p["counts"].get("hand_excess", 0)
            counts["hand_missing"] += p["counts"].get("hand_missing", 0)
    return counts


def verify_round(job, pred, folder):
    report = read(folder / "report.json")
    receipt = verify(job / "video.mp4", pred)
    checks = read(folder / "checksums.json")
    if (
        receipt != read(folder / "receipt.json")
        or digest(folder / "report.json") != checks["results"]["report.json"]
        or any(digest(job / name) != sha for name, sha in checks["source"].items())
    ):
        raise ValueError("评分文件与录像来源不符")
    viewer = report["viewer"]
    events = read(job / "events.json")["events"]
    swaps = [e for e in events if e["action"] == "SWAP"]
    swap = None
    if swaps:
        end = swaps[0]["end"]
        stop = min(
            (
                e["time"]
                for e in events
                if e["time"] > end and e["action"] in ("DRAW", "PLAY")
            ),
            default=report["seconds"],
        )
        swap = {"end": end, "until": stop, "first_exact": None, "updates": []}
    counts = Counter()
    watched = {}
    moves = []
    with (
        (job / "frames.jsonl").open() as truth,
        (pred / "tracks.jsonl").open() as prediction,
    ):
        for f, (a, b) in enumerate(zip(truth, prediction, strict=True)):
            frame = json.loads(a)
            row = json.loads(b)
            if frame["frame"] != f or row["frame"] != f:
                raise ValueError("帧次错位")
            now = row["t_ms"] / 1000
            memory = row["memory"]
            if (
                swap
                and swap["end"] <= now < swap["until"]
                and swap["first_exact"] is None
            ):
                real = bag(
                    [
                        dict(t, seat=0)
                        for t in frame["tiles"]
                        if t["zone"] == "hand" and t["seat"] == viewer
                    ]
                )
                observed = bag([t for t in memory["items"] if t["zone"] == "hand"])
                if real and real == observed:
                    swap["first_exact"] = {
                        "frame": f,
                        "time": now,
                        "lag_ms": round((now - swap["end"]) * 1000),
                    }
            if row["reset"]:
                watched.clear()
            updates = memory.get("updates", [])
            if swap:
                swap["updates"].extend(
                    u for u in updates if u["kind"].startswith("hand_")
                )
            if receipt.get("profile") not in ("v09", "v10", "v11", "v12", "v13", "v14"):
                continue
            refs = [
                dict(t, quad=t["quad_px"])
                for t in frame["tiles"]
                if t["visible"] and t["surface"] != "edge"
            ]
            hits = {
                row["tiles"][j]["id"]: refs[i]
                for i, j in match(refs, row["tiles"]).items()
            }
            for t in row["tiles"]:
                target = hits.get(t["id"])
                if t["zone"] == "river" and t["code"]:
                    watched[f, t["id"]] = target
                for flag in ("consistent_reads", "zoom_read"):
                    if not t.get(flag):
                        continue
                    if not target:
                        verdict = "unmatched"
                    elif (
                        target["zone"] != "meld"
                        or side(target["seat"], viewer) != t["seat"]
                    ):
                        verdict = "wrong_place"
                    elif target["code"] != t["code"]:
                        verdict = "wrong_code"
                    else:
                        verdict = "correct"
                    counts[flag + "_" + verdict] += 1
            for u in updates:
                if u["kind"] != "river_to_meld":
                    continue
                src = watched.get((u["origin_frame"], u["id"]))
                dest = hits.get(u["id"])
                if not src or not dest:
                    outcome = "unverified"
                elif src["id"] != dest["id"]:
                    outcome = "different"
                elif (
                    src["zone"] != "river"
                    or dest["zone"] != "meld"
                    or (side(src["seat"], viewer), side(dest["seat"], viewer))
                    != (u["source"], u["seat"])
                    or u["code"] != src["code"]
                ):
                    outcome = "wrong_label"
                else:
                    outcome = "same"
                moves.append(
                    dict(
                        u,
                        origin_id=src and src["id"],
                        destination_id=dest and dest["id"],
                        outcome=outcome,
                    )
                )
    return {
        "seed": report["seed"],
        "rule": report["rule"],
        "counts": scores(report),
        "claims": report["state"]["claims"],
        "exchange": swap,
        "transfers": moves,
        "readings": counts,
    }


def audit(jobs, predictions, root):
    summary = read(root / "summary.json")
    games = []
    for n in range(summary["games"]):
        folder = root / str(n + 1)
        clip = read(folder / "report.json")["clip"]
        games.append(verify_round(jobs / clip, predictions / clip, folder))
    return games


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("jobs", "predictions", "scores", "output"):
        cli.add_argument(k, type=Path)
    args = cli.parse_args()
    saved(args.output, audit(args.jobs, args.predictions, args.scores))
