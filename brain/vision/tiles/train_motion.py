"""Train a supplementary heatmap for partially exposed tiles held between fingers."""

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from dataset import split
from models import Finder, export, setup
from train_finder import example, objective, prepare


def train(src, output, steps):
    cv2.setNumThreads(1)
    seed = 4501
    rng = random.Random(seed)
    device = setup(seed)
    store = np.load(src, allow_pickle=False)
    data = []
    for im, row in zip(
        store["images"], json.loads(str(store["metadata"])), strict=True
    ):
        if split(row["wall"]) != "train":
            raise ValueError("有非训练牌墙")
        focus = [x for x in row["objects"] if x["focus"] and x["visible"] >= 23]
        if focus:
            data.append(prepare(im, {"objects": focus}))
    print(len(data), flush=True)
    if not data:
        raise ValueError("没有合适的移动样本")
    net = Finder().to(device)
    opt = torch.optim.AdamW(net.parameters())
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 0.002, steps, pct_start=0.1)
    for i in range(steps):
        images, y = zip(*(example(data, rng) for _ in range(12)))
        x = (
            torch.from_numpy(np.stack(images)).to(device).permute(0, 3, 1, 2).float()
            / 127.5
            - 1
        )
        loss, det, geo = objective(net(x), torch.from_numpy(np.stack(y)).to(device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if i % 300 == 0:
            print(i, loss.item(), det.item(), geo.item(), flush=True)
    export(net, output, 3, 224)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--steps", type=int, default=3000)
    train(**vars(p.parse_args()))
