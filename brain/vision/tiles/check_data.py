"""Verify V01 image integrity and split isolation. Can persist a complete in-memory batch."""

import argparse
import hashlib
import json
import random
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from dataset import CODES, SPLITS, pixels, request, rows, split, wall_id


def persist(root):
    if not (root / "pixels.sock").is_socket():
        raise ValueError("没有正在运行的内存批次")
    for s in SPLITS:
        for r in rows(root, s):
            if shutil.disk_usage(root).free < 16 * 1024**3:
                raise OSError("磁盘预留不足")
            path = root / (r["name"] + ".jpg")
            data = path.read_bytes() if path.exists() else request(root, r["name"])
            if hashlib.sha256(data).hexdigest() != r["sha256"]:
                raise ValueError("图像摘要错误")
            if not path.exists():
                with path.open("xb") as fp:
                    fp.write(data)
    print("已核对并保存全部原图")


def audit(root):
    manifest = json.loads((root / "manifest.json").read_text())
    walls = {r["wall"]: r for r in manifest["walls"]}
    if len(walls) != manifest["count"]:
        raise ValueError("牌墙重复")
    expected = set()
    for key, w in walls.items():
        cards = list(range(27)) * 4
        random.Random(w["config"]["seed"]).shuffle(cards)
        if wall_id(cards) != key or len(w["times"]) != manifest["frames"]:
            raise ValueError("牌墙或时刻清单错误")
        expected.update((key, t) for t in w["times"])
    stats = {}
    seen = set()
    names = set()
    for s in SPLITS:
        counts = Counter()
        classes = Counter()
        coverage = {
            k: set()
            for k in ("style", "light", "seat", "room", "cast", "rule", "layout")
        }
        for r in rows(root, s):
            wall = walls[r["wall"]]
            if r["name"] in names or r["sha256"] in seen:
                raise ValueError("样本重复")
            names.add(r["name"])
            seen.add(r["sha256"])
            if wall["split"] != s or split(r["wall"]) != s:
                raise ValueError("同墙跨组")
            if (r["wall"], r["time"]) not in expected or r["size"] != wall["size"]:
                raise ValueError("时刻或尺寸不一致")
            expected.remove((r["wall"], r["time"]))
            for k, values in coverage.items():
                x = wall["config"][k]
                values.update(x if k == "cast" else [x])
            pixels(root, r)
            counts["frames"] += 1
            for obj in r["objects"]:
                q = np.float32(obj["quad"])
                if (
                    q.shape != (4, 2)
                    or not np.isfinite(q).all()
                    or not cv2.isContourConvex(q)
                ):
                    raise ValueError("四边形无效")
                v = obj["visible"]
                if not 0 < v <= obj["inside"] <= 80:
                    raise ValueError("遮挡错误")
                clear = v >= 64 and obj["inside"] == 80 and cv2.contourArea(q) >= 320
                ident = clear and obj["surface"] == "face"
                if clear != obj["clear"] or (
                    obj["code"] not in CODES if ident else obj["code"] is not None
                ):
                    raise ValueError("可见标签错误")
                counts[obj["surface"]] += 1
                if v < obj["inside"]:
                    counts["occluded"] += 1
                if clear:
                    counts["clear_" + obj["surface"]] += 1
                if ident:
                    classes[obj["code"]] += 1
        n = sum(1 for w in walls.values() if w["split"] == s)
        if counts["frames"] != n * manifest["frames"] or counts["frames"] != manifest[
            "totals"
        ].get(s, 0):
            raise ValueError("样本计数错误")
        stats[s] = dict(
            walls=n,
            **counts,
            coverage={k: sorted(v) for k, v in coverage.items()},
            classes=dict(sorted(classes.items())),
        )
    if expected:
        raise ValueError("缺少计划画面")
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--save", action="store_true")
    a = p.parse_args()
    if a.save:
        persist(a.root)
    print(json.dumps(audit(a.root), indent=2))
