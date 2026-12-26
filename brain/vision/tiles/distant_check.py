"""Paired evaluation of small exposed-face crops using the same V11 detector boxes."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
from assessment import saved
from blind import verify
from evaluate import match
from features import CODES, rectify
from meld_focus import shape
from melds import public_face
from predict import WEIGHTS, Reader


def main(jobs, predictions, weights, output):
    cv2.setNumThreads(2)
    base = Reader()
    focus = Reader(faces=weights)
    counts = defaultdict(Counter)
    for j in jobs:
        pred = next(
            d / j.name for d in predictions if (d / j.name / "receipt.json").exists()
        )
        if verify(j / "video.mp4", pred).get("profile") != "v11":
            raise ValueError("需要 V11 预测")
        capture = cv2.VideoCapture(str(j / "video.mp4"))
        with (
            (pred / "tracks.jsonl").open() as fp,
            (j / "frames.jsonl").open() as labels,
        ):
            for r, line in zip(map(json.loads, fp), labels, strict=True):
                if not capture.grab():
                    raise ValueError("视频提前结束")
                if not any(public_face(t) and t["seat"] != 0 for t in r["tiles"]):
                    continue
                truth = json.loads(line)
                refs = [
                    dict(t, quad=t["quad_px"])
                    for t in truth["tiles"]
                    if t["visible"] and t["surface"] != "edge"
                ]
                pairs = {k: refs[i] for i, k in match(refs, r["tiles"]).items()}
                frame = None
                ch = []
                tiles = []
                for k, t in enumerate(r["tiles"]):
                    if not public_face(t) or t["seat"] == 0:
                        continue
                    target = pairs.get(k)
                    q, pt, area = shape(t)
                    if (
                        not target
                        or target["zone"] != "meld"
                        or target["visible"] < 60
                        or area > 425
                    ):
                        continue
                    if frame is None:
                        frame = capture.retrieve()[1]
                    ch.extend(
                        rectify(frame, pt + (q - pt) * s) for s in (1.0, 0.90, 1.1)
                    )
                    tiles.append((t, target, area))
                if not ch:
                    continue
                a, b = base.classify(ch), focus.classify(ch)
                for k, (t, truth, area) in enumerate(tiles):
                    actual = truth["code"]
                    for typ, arr in [
                        ("old", a),
                        ("new", b),
                        ("mix", 0.25 * a + 0.75 * b),
                    ]:
                        vec = arr[k * 3 : k * 3 + 3].mean(0)
                        code = (CODES + ["-"])[vec.argmax()]
                        p = float(vec.max())
                        for key in [
                            typ,
                            typ + "-" + actual,
                            typ + "-" + str(int(area // 100)),
                        ]:
                            c = counts[key]
                            c["n"] += 1
                            c["right"] += code == actual
                            if p > 0.80:
                                c["accept"] += 1
                                c["err"] += code != actual
        capture.release()
        print(j.name[:4], counts["new"], flush=True)
    saved(output, counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("jobs", type=Path, nargs="+")
    p.add_argument("--predictions", type=Path, action="append", required=True)
    p.add_argument("--weights", type=Path, default=WEIGHTS / "distant.onnx")
    p.add_argument("--output", type=Path, required=True)
    main(**vars(p.parse_args()))
