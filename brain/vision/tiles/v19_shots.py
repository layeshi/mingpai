"""Check paired V19 clips; sample original frames at three frequencies before scoring."""

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from assessment import read, validate
from dual_reader import DualReader
from evaluate import match
from v19 import VisionReader, sample


def examine(job, reader):
    # Inference is pixel-only. Precompute before opening any tile identities.
    path = job / "video.mp4"
    runs = {
        fps: [(round(t * 30 / 1000), reader.read(im)) for i, t, im in sample(path, fps)]
        for fps in [5, 15, 30]
    }
    check = validate(job)
    assert check["frames"] == len(runs[30])
    meta = read(job / "events.json")
    events = meta["events"]
    seat = meta["config"]["seat"]
    draw = next(e for e in events if e["seat"] == seat and e["action"] == "DRAW")
    stop = next(
        e["time"]
        for e in events
        if e["seat"] == seat and e["action"] == "PLAY" and e["time"] > draw["time"]
    )
    with (job / "frames.jsonl").open() as stream:
        truth = [json.loads(line)["tiles"] for line in stream]
    reports = {}
    for fps, values in runs.items():
        indices = [i for i, v in values]
        assert indices == list(range(0, len(truth), 30 // fps)), indices
        c = Counter()
        first = None
        for i, tiles in values:
            if not draw["time"] <= i / 30 < stop:
                continue
            cards = truth[i]
            links = match([{"quad": t["quad_px"]} for t in cards], tiles)
            for j, t in enumerate(cards):
                if t["surface"] != "face" or not t["visible"]:
                    continue
                if t["zone"] == "hand" and t["seat"] != seat:
                    continue
                if t["id"] == draw["tiles"][0]:
                    label = "draw"
                elif t["zone"] == "hand":
                    label = "standing"
                elif t["zone"] in ("river", "meld"):
                    label = "public"
                else:
                    continue
                c[label + "_seen"] += 1
                if t["visible"] < 64 or cv2.contourArea(np.float32(t["quad_px"])) < 320:
                    continue
                c[label + "_clear"] += 1
                if j not in links:
                    continue
                q = tiles[links[j]]
                c[label + "_detected"] += 1
                if q["code"] == t["code"]:
                    c[label + "_correct"] += 1
                    if label == "draw" and first is None:
                        first = round(1000 * (stop - i / 30), 2)
                elif q["code"]:
                    c[label + "_wrong"] += 1
        reports[fps] = {"counts": c, "frames": len(values), "advance_ms": first}
    return meta["config"].get(
        "v19_condition", meta["config"].get("v19_profile", "reference")
    ), {
        "check": check,
        "rates": reports,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    cv2.setNumThreads(2)
    result = {}
    for version, reader in [("v183", DualReader()), ("v19", VisionReader())]:
        result[version] = {}
        for clip in sorted(args.folder.glob("*/video.mp4")):
            key, entry = examine(clip.parent, reader)
            assert key not in result[version]
            result[version][key] = entry
            print(
                key,
                version,
                [
                    (
                        fps,
                        r["counts"]["draw_clear"],
                        r["counts"]["draw_correct"],
                        r["advance_ms"],
                    )
                    for fps, r in entry["rates"].items()
                ],
                flush=True,
            )
        reader.worker.shutdown()
    args.output.write_text(json.dumps(result, indent=2) + "\n")
