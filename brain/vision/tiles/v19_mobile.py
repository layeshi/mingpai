"""Separate V19 detector experiment. Never consumed by the locked joint benchmark."""

import argparse
import hashlib
import json
import random
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from dataset import pixels, rows, split
from evaluate import score, stills
from models import block, export, setup
from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
from train_finder import example, objective, prepare
from train_v19 import shift
from v19 import VisionReader

PARENT = "047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f"


class Pyramid(nn.Module):
    """Fuse the stride-4/8/16 levels into the existing 11-channel output format."""

    def __init__(self):
        super().__init__()
        base = mobilenet_v3_small(weights=None)
        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1
        state = weights.get_state_dict(
            progress=False, check_hash=True, weights_only=True
        )
        cached = (
            Path(torch.hub.get_dir()) / "checkpoints" / weights.url.rsplit("/", 1)[-1]
        )
        if hashlib.sha256(cached.read_bytes()).hexdigest() != PARENT:
            raise ValueError("预训练权重不符")
        base.load_state_dict(state)
        # Convert RGB first-layer filters to the desktop BGR input convention.
        with torch.no_grad():
            conv = base.features[0][0]
            conv.weight.copy_(conv.weight.flip(1))
        self.register_buffer(
            "scale",
            torch.tensor([0.225, 0.224, 0.229]).reshape(1, 3, 1, 1).reciprocal() * 0.5,
        )
        self.register_buffer(
            "bias",
            torch.tensor([0.094, 0.044, 0.015]).reshape(1, 3, 1, 1) * 2 * self.scale,
        )
        self.encoder = nn.ModuleList(
            [base.features[:2], base.features[2:4], base.features[4:7]]
        )
        self.reduce = nn.ModuleList([nn.Conv2d(c, 40, 1) for c in (16, 24, 40)])
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.refine = block(40, 40)
        self.output = nn.Sequential(
            block(40, 56), block(56, 48), block(48, 48), nn.Conv2d(48, 11, 1)
        )
        with torch.no_grad():
            self.output[-1].bias[0] = -3.0

    def forward(self, x):
        small = self.encoder[0](x * self.scale + self.bias)
        mid = self.encoder[1](small)
        large = self.encoder[2](mid)
        mid = self.refine(self.reduce[1](mid) + self.up(self.reduce[2](large)))
        return self.output(self.reduce[0](small) + self.up(mid))


class PaddedFinder:
    """The parent detector pads to stride eight. This pyramid requires sixteen."""

    def __init__(self, path):
        self.net = cv2.dnn.readNetFromONNX(str(path))

    def setInput(self, x):
        h, w = x.shape[-2:]
        self.shape = (h // 4, w // 4)
        self.net.setInput(
            np.pad(x, ((0, 0), (0, 0), (0, -h % 16), (0, -w % 16)), mode="edge")
        )

    def forward(self):
        h, w = self.shape
        return self.net.forward()[:, :, :h, :w]


def train(root, out, steps, seed, batch):
    out.mkdir(exist_ok=True, parents=True)
    device = setup(seed)
    cv2.setNumThreads(1)
    rng = random.Random(seed)
    raw = list(rows(root, "train"))
    assert all(split(x["wall"]) == "train" for x in raw)
    data = [prepare(pixels(root, x), x) for x in raw]
    net = Pyramid()
    # Check ONNX and OpenCV support before the long training run.
    export(net, out / "check.onnx", 3, 224)
    probe = PaddedFinder(out / "check.onnx")
    x = torch.randn(1, 3, 104, 168)
    probe.setInput(x.numpy())
    padded = torch.nn.functional.pad(x, (0, 8, 0, 8), mode="replicate")
    np.testing.assert_allclose(
        probe.forward(),
        net(padded).detach().numpy()[:, :, :26, :42],
        atol=5e-4,
        rtol=5e-4,
    )
    net = net.train().to(device)
    opt = torch.optim.AdamW(
        [
            {"params": net.encoder.parameters()},
            {
                "params": [
                    p for k, p in net.named_parameters() if not k.startswith("encoder.")
                ]
            },
        ]
    )
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, [0.0008, 0.0024], steps, pct_start=0.09
    )
    trace = []
    start = time.monotonic()
    for n in range(1, steps + 1):
        images, target = zip(*(example(data, rng) for _ in range(batch)))
        x = np.stack([shift(im, rng) for im in images])
        y = np.stack(target)
        if not np.isfinite(y).all():
            raise ValueError("检测训练标注出现非有限值")
        pred = net(
            torch.from_numpy(x).to(device).permute(0, 3, 1, 2).float() / 127.5 - 1
        )
        loss, det, geom = objective(pred, torch.from_numpy(y).to(device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), max_norm=5.0)
        opt.step()
        sched.step()
        if n == 1 or n % 100 == 0 or n == steps:
            record = [
                n,
                float(loss.detach()),
                float(det.detach()),
                float(geom.detach()),
            ]
            if not np.isfinite(record).all():
                raise ValueError("损失非有限")
            trace.append(record)
            print(record, round(time.monotonic() - start, 1), flush=True)
    model = out / "mobile.onnx"
    torch.save(net.state_dict(), out / "trained.pt")
    export(net, model, 3, 224)
    log = {
        "walls": sorted({x["wall"] for x in raw}),
        "images": len(raw),
        "batch": batch,
        "steps": steps,
        "seed": seed,
        "base": PARENT,
        "device": str(device),
        "trace": trace,
        "weights": hashlib.sha256(model.read_bytes()).hexdigest(),
    }
    (out / "train.json").write_text(json.dumps(log, indent=2, allow_nan=False) + "\n")


def validate(root, out):
    model = out / "mobile.onnx"
    meta = json.loads((out / "train.json").read_text())
    assert meta["weights"] == hashlib.sha256(model.read_bytes()).hexdigest()
    cv2.setNumThreads(2)
    # Compare face localization, back localization, and both. Keep the glyph
    # ensemble identical. Use the same conditions and cutoffs as v19_stills.
    readers = {k: VisionReader() for k in ("faces", "backs", "both")}
    for k, reader in readers.items():
        if k != "backs":
            reader.finder = PaddedFinder(model)
        if k != "faces":
            reader.back.finder = PaddedFinder(model)
    walls = set()
    results = {}
    for condition in ("clean", "blur", "glare", "rotate"):
        metrics = {key: Counter() for key in readers}
        for wall, _name, im, truth in stills(root, "validation", condition):
            assert split(wall) == "validation" and wall not in meta["walls"]
            walls.add(wall)
            for key, reader in readers.items():
                metrics[key].update(score(truth, reader.read(im))[0])
        results[condition] = metrics
        print(
            condition,
            {k: [a["right"], a["wrong"], a["back_right"]] for k, a in metrics.items()},
            flush=True,
        )
    for reader in readers.values():
        reader.worker.shutdown()
    (out / "validation.json").write_text(
        json.dumps(
            {
                "group": "validation",
                "weights": meta["weights"],
                "walls": sorted(walls),
                "results": results,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["train", "validate"])
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--steps", type=int, default=5600)
    cli.add_argument("--batch", type=int, default=12)
    cli.add_argument("--seed", type=int, default=8611)
    args = cli.parse_args()
    if args.action == "train":
        train(args.root, args.out, args.steps, args.seed, args.batch)
    else:
        validate(args.root, args.out)
