"""Supplementary cross-zone audit. Both observers are evaluated on identical endpoints."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from assessment import read, saved
from blind import profiles_from, verify
from evaluate import match


def paired(job, original, current, profiles=("v06", "v07")):
    for p, version in zip((original, current), profiles, strict=True):
        if verify(job / "video.mp4", p).get("profile", "v06") != version:
            raise ValueError("版本顺序不正确")
    last = {}
    counts = defaultdict(Counter)
    small = Counter()
    sources = {}
    links = defaultdict(Counter)
    with (
        (job / "frames.jsonl").open() as truth,
        (original / "tracks.jsonl").open() as a,
        (current / "tracks.jsonl").open() as b,
    ):
        for f, lines in enumerate(zip(truth, a, b, strict=True)):
            row, x, y = map(json.loads, lines)
            if row["frame"] != f or x["frame"] != f or y["frame"] != f:
                raise ValueError("帧号错位")
            refs = [
                dict(t, quad=t["quad_px"])
                for t in row["tiles"]
                if t["visible"] and t["surface"] != "edge"
            ]
            pairs = [match(refs, z["tiles"]) for z in (x, y)]
            matched = {j: refs[i] for i, j in pairs[1].items()}
            for j, t in enumerate(y["tiles"]):
                reason = t.get("link_reason")
                if reason in ("wall_gap", "hand_gap"):
                    before = sources.get((y["segment"], t["id"]))
                    after = matched.get(j)
                    if not before or not after or after["visible"] < 24:
                        outcome = "unverified"
                    elif before["id"] != after["id"]:
                        outcome = "wrong"
                    else:
                        outcome = "same"
                    links[reason][outcome] += 1
                if not t.get("multi_frame"):
                    continue
                small["total"] += 1
                if j not in matched:
                    small["no_match"] += 1
                elif matched[j]["zone"] != "meld":
                    small["other_area"] += 1
                elif matched[j]["code"] == t["code"]:
                    small["correct_meld_name"] += 1
                else:
                    small["wrong_meld_name"] += 1
            for i, t in enumerate(refs):
                zone = t["zone"]
                if t["visible"] < 48 or zone not in ("hand", "wall", "river", "meld"):
                    continue
                ids = [
                    (z["segment"], z["tiles"][m[i]]["id"]) if i in m else None
                    for z, m in zip((x, y), pairs, strict=True)
                ]
                if ids[1] is not None:
                    sources[ids[1]] = t
                previous = last.get(t["id"])
                last[t["id"]] = (zone, ids)
                if previous is None or previous[0] == zone:
                    continue
                c = counts[previous[0] + "_to_" + zone]
                c["total"] += 1
                for profile, before, after in zip(
                    profiles, previous[1], ids, strict=True
                ):
                    if before is not None and after is not None:
                        c[profile + "_paired"] += 1
                        c[profile + "_kept"] += int(before == after)
    return {
        "seed": read(job / "events.json")["config"]["seed"],
        "areas": counts,
        "small": small,
        **({"links": links} if profiles[1] in profiles_from("v08") else {}),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    versions = cli.add_mutually_exclusive_group()
    versions.add_argument("--v08", action="store_true")
    versions.add_argument("--v09", action="store_true")
    versions.add_argument("--v17", action="store_true")
    versions.add_argument("--v16", action="store_true")
    versions.add_argument("--v15c", action="store_true")
    versions.add_argument("--v15b", action="store_true")
    versions.add_argument("--v15", action="store_true")
    versions.add_argument("--v14", action="store_true")
    versions.add_argument("--v13", action="store_true")
    versions.add_argument("--v12", action="store_true")
    versions.add_argument("--v11", action="store_true")
    versions.add_argument("--v10", action="store_true")
    args = cli.parse_args()
    root = args.root
    saved(
        args.output,
        [
            paired(
                path.parent,
                root / "baseline" / path.parent.name,
                root / "current" / path.parent.name,
                ("v14", "v17")
                if args.v17
                else ("v14", "v16")
                if args.v16
                else ("v14", "v15c")
                if args.v15c
                else ("v14", "v15b")
                if args.v15b
                else ("v14", "v15")
                if args.v15
                else ("v13", "v14")
                if args.v14
                else ("v12", "v13")
                if args.v13
                else ("v11", "v12")
                if args.v12
                else ("v10", "v11")
                if args.v11
                else ("v09", "v10")
                if args.v10
                else ("v08", "v09")
                if args.v09
                else ("v07", "v08")
                if args.v08
                else ("v06", "v07"),
            )
            for path in sorted((root / "rounds").glob("*/video.mp4"))
        ],
    )
