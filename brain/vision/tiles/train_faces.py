"""V03. Train on project glyphs and random camera/rectification errors, optionally train scenes."""

import argparse
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from dataset import ROOT, pixels, rows
from features import CODES, CORNERS, normalize, rectify
from models import Faces, export, setup
from torch.nn import functional as F


def glyphs():
    out = []
    for style in ("faces", "ocean"):
        for i, c in enumerate(CODES):
            path = ROOT / "build/virtual" / style / (c + ".png")
            im = cv2.imread(str(path))
            if im is None:
                raise FileNotFoundError("run brain/virtual/patterns.py")
            out.append((i, cv2.resize(im, (64, 64), interpolation=cv2.INTER_AREA)))
    return out


def patches(root):
    if root is None:
        return []
    data = []
    for r in rows(root, "train"):
        im = pixels(root, r)
        # Blur before rectifying to preserve foreshortening and mixed neighbours.
        soft = cv2.GaussianBlur(im, (5, 5), 1.28)
        for t in r["objects"]:
            if t["code"] and t["visible"] >= 76:
                data.append((CODES.index(t["code"]), rectify(im, t["quad"])))
                data.append((CODES.index(t["code"]), rectify(soft, t["quad"])))
    return data


def simulate(base, source, rng, gen):
    is_scene = source and rng.random() < 0.73
    k, img = rng.choice(source if is_scene else base)
    n = len(img)
    sx = rng.randrange(15, 47) if not is_scene else 32
    sy = rng.randrange(15, 45) if not is_scene else 32
    if n != sx or n != sy:
        img = cv2.resize(img, (sx, sy), interpolation=cv2.INTER_AREA)
    # Projective jitter, a random 90-degree origin and sub-pixel translation.
    delta = gen.normal(0, rng.uniform(0.32, 1.85), (4, 2)) + gen.normal(0, 0.95, (1, 2))
    dest = np.roll(CORNERS + delta, rng.randrange(4), axis=0)
    src = np.float32([[0, 0], [sx - 1, 0], [sx - 1, sy - 1], [0, sy - 1]])
    m = cv2.getPerspectiveTransform(src, np.float32(dest))
    img = cv2.warpPerspective(img, m, (32, 32), borderMode=cv2.BORDER_REPLICATE)
    if rng.random() < 0.5:
        img = cv2.GaussianBlur(img, (5, 5), rng.uniform(0.35, 1.22))
    if rng.random() < 0.15:
        a = rng.randrange(32)
        cv2.line(
            img,
            (a, 0),
            (a + rng.randint(-12, 12), 31),
            (245, 248, 250),
            rng.randint(1, 3),
        )
    img = cv2.convertScaleAbs(
        img, alpha=rng.uniform(0.4, 1.07), beta=rng.uniform(0, 64)
    )
    if is_scene and rng.random() < 0.14:
        img = cv2.add(img, rng.uniform(15, 99))
    if rng.random() < 0.10:
        # Non-faces and badly cropped ink must be rejectable.
        k = 27
        if rng.random() < 0.5:
            img[:] = tuple(rng.randint(25, 230) for _ in range(3))
            for _ in range(rng.randint(0, 4)):
                cv2.line(
                    img,
                    (rng.randint(0, 31), 0),
                    (rng.randint(0, 31), 31),
                    (187, 174, 160),
                    rng.randint(1, 10),
                )
        else:
            img[: rng.randint(17, 30)] = (90, 110, 140)
    return img, k


def train(output, root, steps, seed):
    rng = random.Random(seed)
    gen = np.random.default_rng(seed)
    device = setup(seed)
    cv2.setNumThreads(1)
    base = glyphs()
    source = patches(root)
    print(f"{device} | {len(base)} glyphs, {len(source)} training patches", flush=True)
    net = Faces().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, 0.003, steps, pct_start=0.1)
    for step in range(1, steps + 1):
        images, classes = zip(*(simulate(base, source, rng, gen) for _ in range(128)))
        x = normalize(images)
        x += gen.standard_normal(x.shape, dtype=np.float32) * rng.uniform(0.02, 0.28)
        y = torch.tensor(classes, device=device)
        logits = net(torch.from_numpy(x).to(device))
        loss = F.cross_entropy(logits, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        schedule.step()
        if step % 100 == 0:
            print(
                step,
                loss.item(),
                (logits.argmax(1) == y).float().mean().item(),
                flush=True,
            )
    export(net, output, 3, 32)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--steps", type=int, default=3300)
    parser.add_argument("--seed", type=int, default=20261225)
    args = parser.parse_args()
    train(args.output, args.data, args.steps, args.seed)
