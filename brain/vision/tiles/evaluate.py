"""Match image-only predictions to independent V01 annotations after inference."""

import argparse
import hashlib
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from dataset import annotate, pixels, rows, wall_id
from features import CODES
from predict import WEIGHTS, Reader, frames, intersection


def match(truth, pred):
    a = np.float32([o["quad"] for o in truth]).reshape(-1, 4, 2)
    b = np.float32([o["quad"] for o in pred]).reshape(-1, 4, 2)
    lo = np.maximum(a.min(1)[:, None], b.min(1))
    hi = np.minimum(a.max(1)[:, None], b.max(1))
    pairs = []
    for i, j in zip(*np.where((hi > lo).all(-1))):
        shared = intersection(a[i], b[j])
        union = cv2.contourArea(a[i]) + cv2.contourArea(b[j]) - shared
        if union > 0 and shared / union >= 0.5:
            pairs.append((shared / union, int(i), int(j)))
    result = {}
    used = set()
    for _, i, j in sorted(pairs, reverse=True):
        if i not in result and j not in used:
            result[i] = j
            used.add(j)
    return result


def score(truth, pred):
    counts = Counter(frames=1, outputs=len(pred))
    by_class = defaultdict(Counter)
    pairs = match(truth, pred)
    counts["matched"] = len(pairs)
    counts["unmatched"] = len(pred) - len(pairs)
    counts["unmatched_named"] = sum(
        p["code"] is not None for j, p in enumerate(pred) if j not in pairs.values()
    )
    counts["border_named"] = sum(
        o.get("border", False) and bool(o["code"]) for o in pred
    )
    counts["border_unmatched_named"] = sum(
        o.get("border", False) and bool(o["code"]) and j not in pairs.values()
        for j, o in enumerate(pred)
    )
    errors = []
    for i, t in enumerate(truth):
        p = pred[pairs[i]] if i in pairs else None
        if p and p["code"] and p.get("border"):
            if not t["code"]:
                counts["border_unverified"] += 1
            elif p["code"] == t["code"]:
                counts["border_correct"] += 1
            else:
                counts["border_wrong"] += 1
        if p and p["code"] and not t["code"]:
            counts["no_clear_truth_named"] += 1
        if t["surface"] == "back":
            if t["clear"]:
                counts["clear_back"] += 1
                if p:
                    counts["back_detected"] += 1
                if p and p["surface"] == "back":
                    counts["back_right"] += 1
            if p and p["code"]:
                counts["back_named"] += 1
        if t["inside"] == 80 and 24 <= t["visible"] < 64:
            counts["occluded"] += 1
            if p:
                counts["occluded_found"] += 1
                if p["state"] == "occluded":
                    counts["occluded_flagged"] += 1
                if p["code"]:
                    counts["occluded_named"] += 1
        if not t["code"]:
            continue
        k = t["code"]
        c = by_class[k]
        c["clear"] += 1
        counts["clear"] += 1
        if p:
            counts["detected"] += 1
            c["detected"] += 1
            outcome = (
                "right" if p["code"] == k else ("wrong" if p["code"] else "rejected")
            )
        else:
            outcome = "miss"
        counts[outcome] += 1
        c[outcome] += 1
        if outcome != "right":
            errors.append(
                {"truth": k, "quad": t["quad"], "result": p, "reason": outcome}
            )
    return counts, by_class, errors


def ratio(n, d):
    return round(n / d, 6) if d else None


def summary(c):
    return {
        "counts": dict(c),
        "recall": ratio(c["detected"], c["clear"]),
        "classified_per_match": ratio(c["right"], c["detected"]),
        "accuracy_when_named": ratio(c["right"], c["right"] + c["wrong"]),
        "end_to_end": ratio(c["right"], c["clear"]),
        "matched_per_prediction": ratio(c["matched"], c["outputs"]),
        "back_recall": ratio(c["back_right"], c["clear_back"]),
        "occlusion_recall": ratio(c["occluded_flagged"], c["occluded"]),
    }


def evaluate(reader, samples, errors=None):
    tally = Counter()
    classes = defaultdict(Counter)
    per_wall = defaultdict(Counter)
    ms = []
    for key, name, image, truth in samples:
        start = time.perf_counter()
        pred = reader.read(image)
        ms.append((time.perf_counter() - start) * 1000)
        c, byclass, failures = score(truth, pred)
        tally.update(c)
        per_wall[key].update(c)
        for k, v in byclass.items():
            classes[k].update(v)
        if errors:
            print(
                json.dumps(
                    {"name": name, "errors": failures, "predictions": pred},
                    separators=(",", ":"),
                ),
                file=errors,
            )
    if not ms:
        raise ValueError("评测样本为空")
    return dict(
        **summary(tally),
        ms_p95=round(float(np.percentile(ms, 95)), 2),
        classes={k: dict(classes[k]) for k in CODES},
        walls={k: summary(c) for k, c in per_wall.items()},
    )


def stress(img, truth, condition):
    if condition == "rotate":
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        truth = [
            dict(o, quad=[[img.shape[1] - 1 - y, x] for x, y in o["quad"]])
            for o in truth
        ]
    if condition == "blur":
        img = cv2.GaussianBlur(img, (5, 5), 1.3)
    if condition == "glare":
        # A controlled overexposed band. No label information is used to place the band.
        h, w = img.shape[:2]
        line = np.arange(w)[None, :] - 0.35 * w - 0.4 * np.arange(h)[:, None]
        img = np.clip(
            img + 115 * np.exp(-0.5 * (line / (0.06 * w)) ** 2)[:, :, None], 0, 255
        ).astype(np.uint8)
    return img, truth


def stills(root, group, condition):
    for r in rows(root, group):
        yield r["wall"], r["name"], *stress(pixels(root, r), r["objects"], condition)


def clips(root, exclude, interval):
    for video in sorted(root.glob("*/video.mp4")):
        folder = video.parent
        wall = json.loads((folder / "record.json").read_text())["wall"]
        key = wall_id(wall)
        if key in exclude:
            raise ValueError("录像与开发场景重叠")
        with (folder / "frames.jsonl").open() as fp:
            labels = enumerate(fp)
            for i, t, img in frames(video, interval, 0):
                for j, line in labels:
                    if j == i:
                        break
                else:
                    raise ValueError("录像标注不足")
                row = json.loads(line)
                if row["frame"] != i or abs(row["t_ms"] - t) > 1:
                    raise ValueError("录像不同步")
                yield (
                    key,
                    folder.name + "-" + str(i),
                    img,
                    annotate(row["tiles"], wall, img.shape[:2][::-1]),
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("--group", choices=("validation", "test"), default="validation")
    p.add_argument("--clips", type=Path)
    p.add_argument("--interval", type=int, default=1)
    p.add_argument(
        "--stress", choices=("none", "rotate", "blur", "glare"), default="none"
    )
    p.add_argument("--finder", type=Path, default=WEIGHTS / "finder.onnx")
    p.add_argument("--faces", type=Path, default=WEIGHTS / "faces.onnx")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--errors", type=Path)
    a = p.parse_args()
    cv2.setNumThreads(4)
    reader = Reader(a.finder, a.faces)
    samples = stills(a.data, a.group, a.stress)
    if a.clips:
        if a.stress != "none":
            p.error("压力复测仅适用于抽样图集")
        used = {
            w["wall"]
            for w in json.loads((a.data / "manifest.json").read_text())["walls"]
        }
        samples = clips(a.clips, used, a.interval)
    from contextlib import nullcontext

    with a.errors.open("x") if a.errors else nullcontext() as fp:
        results = evaluate(reader, samples, fp)
    results["models"] = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in [a.finder, a.faces]
    }
    results["source"] = "clips" if a.clips else a.group
    results["stress"] = a.stress
    a.output.write_text(json.dumps(results, indent=2) + "\n")
    print({k: v for k, v in results.items() if k not in ("classes", "walls")})
