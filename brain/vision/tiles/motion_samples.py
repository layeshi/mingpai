"""Additional V05 training crops from partially obscured transfers on the same training walls."""

import argparse
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from dataset import ROOT, render, split, wall_id

sys.path.insert(0, str(ROOT / "brain/virtual"))
from plan import build_legacy as build


def generate(w):
    cfg = w["config"]
    if split(w["wall"]) != "train":
        raise ValueError("不能从验证或测试墙训练")
    plan = build(cfg)
    if wall_id(plan["record"]["wall"]) != w["wall"]:
        raise ValueError("墙不符")
    rng = random.Random(cfg["seed"] + 550)
    holds = [h for h in plan["holds"] if h[3] > 25]
    rng.shuffle(holds)
    focuses = sorted(holds, key=lambda h: h[0] != 0)
    result = []
    selected = focuses[:4] + [h for h in focuses if h[0] != 0][:8]
    if not selected:
        return []
    plan["times"] = [
        a + (b - a) * rng.uniform(0.08, 0.92) for _, _, _, a, b in selected
    ]
    plan["size"] = [1152, 648]
    for (data, tiles), (_, _, target, _, _) in zip(render(plan), selected):
        t = tiles[target]
        if t["visible"] < 12:
            continue
        q = np.float32(t["quad_px"])
        if cv2.contourArea(q) < 90:
            continue
        x, y = q.mean(0).astype(int)
        if not (0 < x < 1152 and 0 < y < 648):
            continue
        x = int(np.clip(x - 144, 0, 1152 - 288))
        y = int(np.clip(y - 144, 0, 648 - 288))
        items = []
        for a in tiles:
            if a["visible"] < 12:
                continue
            poly = np.float32(a["quad_px"]) - [x, y]
            centre = poly.mean(0)
            if (centre >= 0).all() and (centre < 288).all():
                items.append(
                    {
                        "quad": poly.tolist(),
                        "surface": a["surface"],
                        "visible": a["visible"],
                        "focus": a["id"] == target,
                    }
                )
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        result.append((frame[y : y + 288, x : x + 288].copy(), items))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    walls = [
        w
        for w in json.loads((a.root / "manifest.json").read_text())["walls"]
        if w["split"] == "train"
    ]
    imgs = []
    meta = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for w, batch in zip(walls, pool.map(generate, walls)):
            for image, items in batch:
                imgs.append(image)
                meta.append({"wall": w["wall"], "objects": items})
            print(w["config"]["seed"], len(batch), len(imgs), flush=True)
    np.savez_compressed(a.output, images=np.array(imgs), metadata=json.dumps(meta))
