"""Train an optional small-face reader from training walls and the original project glyphs."""

import argparse
import json
import math
import random
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
from dataset import pixels, rows, split, wall_id
from evaluate import match
from features import CODES, CORNERS, normalize, rectify
from models import Faces, export, setup
from predict import Reader, frames
from train_faces import glyphs


def patches(root, split):
    images = [[] for _ in CODES]
    walls = set()
    for row in rows(root, split):
        walls.add(row["wall"])
        im = pixels(root, row)
        for obj in row["objects"]:
            if obj["code"] and obj["visible"] >= 76:
                images[CODES.index(obj["code"])].append(rectify(im, obj["quad"]))
    print(split, len(walls), "walls", sum(map(len, images)), "faces", flush=True)
    if not all(images):
        raise ValueError("缺少训练牌种")
    return images


def simulate(tiles, base, rng, gen):
    # Render a foreshortened face in the camera plane BEFORE correcting
    # perspective. Rectifying first and then blurring misses directional aliasing.
    k = rng.choice((*range(27), 16, 25))
    im = (
        rng.choice(tiles[k])
        if not base or rng.random() < 0.82
        else base[k + 27 * rng.randrange(2)][1]
    )
    w = rng.uniform(10, 23)
    h = rng.uniform(6, 14)
    if rng.random() < 0.50:
        w, h = h, w
    angle = rng.uniform(-math.pi, math.pi)
    u = math.cos(angle)
    v = math.sin(angle)
    skew = rng.uniform(-0.56, 0.56)
    axes = np.float32([[w * u, w * v], [h * (skew * u - v), h * (skew * v + u)]])
    q = (CORNERS / 31 - 0.5) @ axes + gen.uniform(18, 22, (1, 2)).astype(np.float32)
    m = cv2.getPerspectiveTransform(CORNERS * ((len(im) - 1) / 31), 2 * q + 0.5)
    patch = cv2.warpPerspective(im, m, (80, 80), borderMode=cv2.BORDER_REPLICATE)
    patch = cv2.resize(patch, (40, 40), interpolation=cv2.INTER_AREA)
    if rng.random() < 0.65:
        yuv = cv2.cvtColor(patch, cv2.COLOR_BGR2YUV_I420)
        patch = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_I420)
    if rng.random() < 0.65:
        patch = cv2.GaussianBlur(patch, (3, 3), rng.uniform(0.24, 0.72))
    patch = cv2.convertScaleAbs(
        patch, alpha=rng.uniform(0.60, 1.08), beta=rng.uniform(-10, 45)
    )
    perturb = gen.normal(0, rng.uniform(0.12, 0.85), (4, 2)) + gen.normal(
        0, 0.46, (1, 2)
    )
    crop = rectify(patch, q + perturb)
    if rng.random() < 0.08:
        k = len(CODES)
        crop[: rng.randint(17, 32)] = tuple(rng.randrange(70, 255) for _ in range(3))
    return crop, k


def board_patches(folder):
    # Project both ideal and detector quads against a genuinely compressed frame.
    result = [[] for _ in CODES]
    detector = Reader()
    for style in ("jade", "ocean"):
        root = folder / style
        plan = json.loads((root / "plan.json").read_text())
        if (
            split(wall_id(plan["record"]["wall"])) != "train"
            or plan["config"]["style"] != style
        ):
            raise ValueError("非训练牌墙或样式不符")
        with tempfile.TemporaryDirectory() as tmp:
            clip = Path(tmp) / "train.mp4"
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-framerate",
                    "5",
                    "-i",
                    str(root / "%04d.jpg"),
                    "-vf",
                    "scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p",
                    "-colorspace",
                    "bt709",
                    "-color_primaries",
                    "bt709",
                    "-color_trc",
                    "bt709",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "fast",
                    "-crf",
                    "15",
                    str(clip),
                ],
                check=True,
            )
            for i, _, im in frames(clip, 1, 0):
                refs = json.loads((root / f"{i:04d}.json").read_text())
                pred = detector.read(im)
                linked = match(refs, pred)
                for k, t in enumerate(refs):
                    patches = result[CODES.index(t["code"])]
                    patches.append(rectify(im, t["quad"]))
                    if k in linked:
                        patches.append(rectify(im, pred[linked[k]]["quad"]))
    print("rendered crops", sum(map(len, result)), flush=True)
    return result


def augment(small, large, rng, gen):
    k = rng.choice((*range(27), 16, 25))
    im = rng.choice(small[k] if rng.random() < 0.83 else large[k])
    q = (
        CORNERS
        + gen.normal(0, rng.uniform(0.1, 1.55), (4, 2))
        + gen.normal(0, 1.15, (1, 2))
    )
    crop = rectify(im, np.roll(q, rng.randrange(4), axis=0))
    if rng.random() < 0.20:
        crop = cv2.GaussianBlur(crop, (5, 5), rng.uniform(0.3, 1.4))
    if rng.random() < 0.09:
        k = len(CODES)
        crop[: rng.randint(18, 32)] = tuple(rng.randrange(55, 250) for _ in range(3))
    return crop, k


def train(data, output, steps, seed, boards=None):
    device = setup(seed)
    cv2.setNumThreads(1)
    rng = random.Random(seed)
    gen = np.random.default_rng(seed)
    tiles = patches(data, "train")
    base = glyphs() if not boards else None
    small = board_patches(boards) if boards else None
    net = Faces().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 0.003, steps, pct_start=0.1)
    for step in range(1, steps + 1):
        crops, labels = zip(
            *(
                (
                    augment(small, tiles, rng, gen)
                    if small
                    else simulate(tiles, base, rng, gen)
                )
                for _ in range(128)
            )
        )
        x = normalize(crops)
        x += gen.standard_normal(x.shape, dtype=np.float32) * rng.uniform(0.03, 0.27)
        y = torch.tensor(labels, device=device)
        out = net(torch.from_numpy(x).to(device))
        loss = torch.nn.functional.cross_entropy(out, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 200 == 0:
            print(
                step,
                round(loss.item(), 4),
                round((out.argmax(1) == y).float().mean().item(), 4),
                flush=True,
            )
    export(net, output, 3, 32)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--boards", type=Path)
    p.add_argument("--steps", type=int, default=4800)
    p.add_argument("--seed", type=int, default=20261226)
    train(**vars(p.parse_args()))
