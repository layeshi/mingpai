"""Offline V03 diagnostic on already scored videos. Does not infer events or learn from them."""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from dataset import ROOT
from evaluate import match

sys.path.insert(0, str(ROOT / "brain/virtual"))
from audit import references


def report(clips, details):
    observed = {}
    with details.open() as fp:
        for line in fp:
            r = json.loads(line)
            if r["name"] in observed:
                raise ValueError("重复帧")
            observed[r["name"]] = r["predictions"]
    results = []
    for file in sorted(clips.glob("*/video.mp4")):
        job = file.parent
        checks = [
            {
                "clip": job.name,
                "time": a["time"],
                "until": a["until"],
                "code": a["code"],
                "tile": a["id"],
                "expected": a["seen"],
                "frames": 0,
                "right": 0,
                "wrong": 0,
            }
            for a in references(job)
            if a["seen"] >= 2
        ]
        fps = json.loads((job / "settings.json").read_text())["format"][2]
        with (job / "frames.jsonl").open() as fp:
            for i, line in enumerate(fp):
                pred = observed.pop(job.name + "-" + str(i))
                for c in checks:
                    if not c["time"] <= i / fps < c["until"]:
                        continue
                    t = json.loads(line)["tiles"][c["tile"]]
                    q = t["quad_px"]
                    if (
                        t["surface"] != "face"
                        or t["visible"] < 64
                        or cv2.contourArea(np.float32(q)) < 320
                    ):
                        continue
                    c["frames"] += 1
                    pairs = match([{"quad": q}], pred)
                    if pairs:
                        code = pred[pairs[0]]["code"]
                        if code:
                            c["right" if code == c["code"] else "wrong"] += 1
        if any(c["expected"] != c["frames"] for c in checks):
            raise ValueError("时间窗口不符")
        results.extend(checks)
    if observed:
        raise ValueError("有未核对画面")
    return {
        "windows": len(results),
        "at_least_two_correct_frames": sum(c["right"] >= 2 for c in results),
        "items": results,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("clips", type=Path)
    p.add_argument("details", type=Path)
    args = p.parse_args()
    print(json.dumps(report(args.clips, args.details), indent=2))
