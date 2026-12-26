"""Paired diagnostic for the same studio frames, with and without camera-motion blur."""

import argparse
import json
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from assessment import check_meta, saved, validate, validate_pair
from blind import predict, verify
from ledger import validate_row
from round_metrics import Cases, Vision, side
from sensor import stress
from trajectory import Performance


def pair(job, dest):
    dest.mkdir(parents=True)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        temp = Path(tmp)
        for file in ("video.mp4", "settings.json", "frames.jsonl", "events.json"):
            shutil.copyfile(job / file, temp / file)
        videos = [
            stress(temp, seed=317, drop=0, blur=v, exposure=0, crf=20)
            for v in (0, 0.55)
        ]
        names = ["encoded", "motion_blur"]
        for name, video in zip(names, videos, strict=True):
            predict(video / "video.mp4", dest / name)
        plan, spec, _events, key, _ = check_meta(job, development=True)
        validate(job)
        perf = Performance(plan)
        config = plan["config"]
        groups = defaultdict(Counter)
        for name, video in zip(names, videos, strict=True):
            verify(video / "video.mp4", dest / name)
            vision = Vision(Cases())
            segment = 1
            ms = -1
            with (
                (job / "frames.jsonl").open() as source,
                (videos[1] / "frames.jsonl").open() as flags,
                (dest / name / "tracks.jsonl").open() as pred,
            ):
                for i, (a, b, c) in enumerate(zip(source, flags, pred, strict=True)):
                    frame, stress_row, row = map(json.loads, (a, b, c))
                    validate_row(row, i, ms, segment)
                    segment, ms = row["segment"], row["t_ms"]
                    validate_pair(perf, frame, row, spec)
                    if (
                        stress_row["source_frame"] != i
                        or stress_row["held"]
                        or stress_row["tiles"] != frame["tiles"]
                    ):
                        raise ValueError("传感器试片时序不一致")
                    before = vision.counts.copy()
                    vision.step(
                        [
                            dict(t, seat=side(t["seat"], config["seat"]))
                            for t in frame["tiles"]
                        ],
                        row,
                    )
                    delta = vision.counts - before
                    group = "affected" if stress_row["blur_radius"] else "still"
                    counts = groups[group + "_" + name]
                    for k in (
                        "frames",
                        "clear",
                        "miss",
                        "wrong",
                        "right",
                        "rejected",
                        "unmatched_named",
                    ):
                        counts[k] += delta[k]
        for group in ("affected", "still"):
            if (
                groups[group + "_encoded"]["clear"]
                != groups[group + "_motion_blur"]["clear"]
            ):
                raise ValueError("成对图像的清晰分母不同")
        return {
            "seed": config["seed"],
            "light": config["light"],
            "wall": key,
            "groups": groups,
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("jobs", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True)
    results = [pair(job, args.out / job.name) for job in args.jobs]
    if len({r["wall"] for r in results}) != len(results):
        raise ValueError("重复牌墙")
    saved(args.out / "conditions.json", results)
