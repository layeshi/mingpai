"""Recreate blue-back supervision at V01 capture times, preserving source images and all faces."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from check_data import audit
from dataset import ROOT, SPLITS, annotate, rows, wall_id

sys.path.insert(0, str(ROOT / "brain/virtual"))
from plan import build_legacy as build


def project(scene):
    if scene["config"]["style"] != "ocean":
        return None
    plan = build(scene["config"])
    if wall_id(plan["record"]["wall"]) != scene["wall"]:
        raise ValueError("牌墙未复现")
    with tempfile.TemporaryDirectory() as d:
        folder = Path(d)
        path = folder / "plan.json"
        path.write_text(
            json.dumps(dict(plan, times=scene["times"], size=scene["size"]))
        )
        r = subprocess.run(
            [
                "blender",
                "-b",
                "--factory-startup",
                "--python-exit-code",
                "1",
                "-P",
                "brain/vision/tiles/project_backs.py",
            ],
            check=False,
            cwd=ROOT,
            env=dict(os.environ, MINGJU_SHOT=str(path), SIZE="100", SAMPLES="4"),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        if r.returncode:
            raise ValueError(r.stdout[-2000:])
        labels = json.loads((folder / "labels.json").read_text())
    out = {
        t: annotate(ts, plan["record"]["wall"], scene["size"])
        for t, ts in zip(scene["times"], labels, strict=True)
    }
    if not any(
        o["surface"] == "back" and o["clear"] for frame in out.values() for o in frame
    ):
        raise ValueError("蓝背标注仍为空")
    return out


def rebuild(src, out, workers):
    meta = json.loads((src / "manifest.json").read_text())
    audit(src)
    records = {(r["wall"], r["time"]): r for split in SPLITS for r in rows(src, split)}
    out.mkdir(parents=True, exist_ok=False)
    stats = {group: Counter() for group in SPLITS}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for wall, labels in zip(
            meta["walls"], pool.map(project, meta["walls"]), strict=True
        ):
            split = wall["split"]
            counts = stats[split]
            with (out / (split + ".jsonl")).open("a") as dst:
                for t in wall["times"]:
                    r = records.pop((wall["wall"], t))
                    if labels is not None:
                        faces = [o for o in r["objects"] if o["surface"] == "face"]
                        if faces != [o for o in labels[t] if o["surface"] == "face"]:
                            raise ValueError(f"场景正面未复现 {r['name']}")
                        counts["blue_frames"] += 1
                        counts["old_backs"] += len(r["objects"]) - len(faces)
                        counts["new_backs"] += len(labels[t]) - len(faces)
                        counts["clear_backs"] += sum(
                            o["surface"] == "back" and o["clear"] for o in labels[t]
                        )
                        r["objects"] = labels[t]
                    name = r["name"] + ".jpg"
                    shutil.copyfile(src / name, out / name)
                    print(json.dumps(r, separators=(",", ":")), file=dst)
            print(split, wall["config"]["seed"], counts, flush=True)
    if records:
        raise ValueError("遗留样本")
    shutil.copyfile(src / "manifest.json", out / "manifest.json")
    result = {"audit": audit(out), "changes": stats}
    (out / "relabel.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, choices=(1, 2), default=2)
    rebuild(**vars(p.parse_args()))
