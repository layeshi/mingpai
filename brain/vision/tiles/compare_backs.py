"""Compare frozen finders by tile set, counting false names and missed backs."""

import argparse
import json
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
from blind import digest, fingerprint
from dataset import pixels, rows
from dual_reader import DualReader
from evaluate import score, summary
from predict import WEIGHTS, Reader


def measure(root, group, model, dual=False):
    sets = {
        w["wall"]: w["config"]["style"]
        for w in json.loads((root / "manifest.json").read_text())["walls"]
    }
    counts = defaultdict(Counter)
    reader = DualReader() if dual else Reader(finder=model)
    times = []
    for r in rows(root, group):
        im = pixels(root, r)
        start = time.perf_counter()
        result = reader.read(im)
        times.append((time.perf_counter() - start) * 1000)
        values, _, _ = score(r["objects"], result)
        counts[sets[r["wall"]]].update(values)
        counts["all"].update(values)
    if not counts:
        raise ValueError("没有图片")
    return {
        "finder": digest(model) if not dual else fingerprint(profile="v07"),
        "median_ms": round(statistics.median(times), 2),
        "group": group,
        "results": {k: summary(v) for k, v in counts.items()},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("group", choices=("validation", "test"))
    p.add_argument("out", type=Path)
    p.add_argument("--finder", type=Path, default=WEIGHTS / "finder.onnx")
    p.add_argument("--dual", action="store_true")
    a = p.parse_args()
    cv2.setNumThreads(3)
    data = measure(a.root, a.group, a.finder, a.dual)
    with a.out.open("x") as fp:
        print(json.dumps(data, indent=2), file=fp)
    for name, report in data["results"].items():
        print(
            name,
            report["back_recall"],
            report["end_to_end"],
            report["counts"].get("wrong", 0),
        )
