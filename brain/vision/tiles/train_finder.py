"""V02. Dense tile centres, four ordered vertices, front/back and visibility heads."""

import argparse
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from dataset import pixels, rows
from models import Finder, export, setup
from torch.nn import functional as F

SIZE = 224
STRIDE = 4
GRID = SIZE // STRIDE
LOCAL = np.mgrid[-2:3, -2:3].reshape(2, -1)[::-1].T


def prepare(im, r):
    objects = r["objects"]
    q = np.float32([x["quad"] for x in objects]).reshape(-1, 4, 2)
    back = np.float32([x["surface"] == "back" for x in objects])
    visible = np.float32([x["visible"] for x in objects]) / 80.0
    return im, q, back, visible


def example(data, rng):
    im, q, back, visible = rng.choice(data)
    h, w = im.shape[:2]
    # Crop on the source frame, favour dense neighbourhoods without omitting negatives.
    focus = (rng.uniform(0, w), rng.uniform(0, h))
    if len(q) and rng.random() < 0.84:
        x, y = q[rng.randrange(len(q))].mean(axis=0)
        focus = (float(x) + rng.uniform(-65, 65), float(y) + rng.uniform(-65, 65))
    angle = rng.uniform(-12, 12) if rng.random() < 0.72 else rng.uniform(-180, 180)
    if rng.random() < 0.27:
        angle += rng.choice((90, 180, 270))
    scale = rng.uniform(0.68, 1.42)
    m = cv2.getRotationMatrix2D(focus, angle, scale)
    m[:, 2] += np.float64([SIZE / 2, SIZE / 2]) - focus
    img = cv2.warpAffine(im, m, (SIZE, SIZE), borderMode=cv2.BORDER_REPLICATE)
    if rng.random() < 0.34:
        img = cv2.GaussianBlur(img, (5, 5), rng.uniform(0.35, 1.35))
    if rng.random() < 0.18:
        # Strong reflected light across a portion of the crop.
        coord = np.arange(SIZE, dtype=np.float32)
        distance = (
            coord[None, :]
            - rng.uniform(0, SIZE)
            - coord[:, None] * rng.uniform(-0.7, 0.7)
        )
        light = rng.uniform(40, 126) * np.exp(
            -0.5 * (distance / rng.uniform(18, 85)) ** 2
        )
        img = cv2.add(img, cv2.cvtColor(light.astype(np.uint8), cv2.COLOR_GRAY2BGR))
    if rng.random() < 0.2:
        g = rng.randint(80, 255)
        cv2.line(
            img,
            (rng.randrange(SIZE), 0),
            (rng.randrange(SIZE), SIZE),
            (g, g, g),
            rng.randint(1, 5),
        )
    img = cv2.convertScaleAbs(
        img, alpha=rng.uniform(0.70, 1.23), beta=rng.uniform(-20, 25)
    )
    m = m.astype(np.float32)
    q = q @ m[:, :2].T + m[:, 2]
    target = np.zeros((GRID, GRID, 11), dtype=np.float32)
    if not len(q):
        return img, target
    centre = q.mean(1)
    area = (
        np.abs(np.linalg.det(np.stack((q[:, 2] - q[:, 0], q[:, 3] - q[:, 1]), 1))) * 0.5
    )
    use = ((centre > 0) & (centre < SIZE)).all(1) & (area >= 115) & (visible >= 0.28)
    if not np.any(use):
        return img, target
    q = q[use]
    v = visible[use]
    b = back[use]
    # Back surfaces have opposite winding in the simulator. Never supervise their identity.
    q[b > 0] = q[b > 0, ::-1]
    c = centre[use]
    xy = (c[:, None, :] // STRIDE).astype(np.int32) + LOCAL
    delta = (xy + 0.5) * STRIDE - c[:, None, :]
    d2 = np.sum(delta**2, axis=2)
    heat = np.exp(-d2 / 16.0)
    heat /= heat.max(axis=1, keepdims=True)
    mask = ((xy >= 0) & (xy < GRID)).all(2)
    ii, jj = np.nonzero(mask)
    x, y = xy[ii, jj].T
    # In crowded rows a cell belongs to the nearest peak.
    order = np.argsort(-d2[ii, jj])
    x, y, ii, jj = x[order], y[order], ii[order], jj[order]
    target[y, x, 0] = heat[ii, jj]
    target[y, x, 1:9] = ((q[ii] - ((xy[ii, jj, None, :] + 0.5) * STRIDE)) / 24).reshape(
        -1, 8
    )
    target[y, x, 9] = b[ii]
    target[y, x, 10] = (v[ii] >= 0.80).astype(np.float32)
    return img, target


def objective(pred, y):
    # Corner supervision invariant to the arbitrary starting corner of each rotated tile.
    p = pred.permute(0, 2, 3, 1)
    gt = y[..., 0]
    heat = p[..., 0]
    bce = F.binary_cross_entropy_with_logits
    weight = gt.square()
    denom = weight.sum().clamp(min=1)
    detection = (
        bce(heat, gt, reduction="none") * (heat.sigmoid() - gt).square()
    ).sum() / denom
    corners = p[..., 1:9]
    truth = y[..., 1:9]
    losses = []
    for offset in range(0, 8, 2):
        # Gentle quadratic region within about 1.5 pixels.
        ref = torch.roll(truth, offset, -1) if offset else truth
        losses.append(
            F.smooth_l1_loss(corners, ref, reduction="none", beta=0.06).mean(-1)
        )
    geometry = torch.stack(losses, 0).amin(0)
    surface = bce(p[..., 9], y[..., 9], reduction="none")
    clear = bce(p[..., 10], y[..., 10], reduction="none")
    loss = (
        detection
        + ((geometry * 2.25 + surface * 0.25 + clear * 0.22) * weight).sum() / denom
    )
    return loss, detection, (geometry * weight).sum() / denom


def train(root, output, steps, seed, batch):
    device = setup(seed)
    cv2.setNumThreads(1)
    rng = random.Random(seed)
    data = [prepare(pixels(root, r), r) for r in rows(root, "train")]
    if not data:
        raise ValueError("没有训练图")
    print(device, len(data), flush=True)
    net = Finder().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 0.0024, steps, pct_start=0.09)
    start = time.monotonic()
    for i in range(1, steps + 1):
        x, y = zip(*(example(data, rng) for _ in range(batch)))
        images = (
            torch.from_numpy(np.stack(x)).to(device).permute(0, 3, 1, 2).float() / 127.5
            - 1
        )
        targets = torch.from_numpy(np.stack(y)).to(device)
        pred = net(images)
        loss, det, geom = objective(pred, targets)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if i % 100 == 0 or i == 1:
            print(
                i,
                loss.item(),
                det.item(),
                geom.item(),
                round(time.monotonic() - start, 1),
                flush=True,
            )
        if i in (800, 1800) and i < steps:
            import copy

            export(copy.deepcopy(net), output.with_suffix(f".{i}.onnx"), 3, SIZE)
    export(net, output, 3, SIZE)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--steps", type=int, default=5600)
    p.add_argument("--seed", type=int, default=8611)
    p.add_argument("--batch", type=int, default=12)
    args = p.parse_args()
    train(**vars(args))
