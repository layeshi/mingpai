"""Fine-tune the existing fused ONNX detector and glyph CNN on training walls only."""

import argparse
import hashlib
import json
import random
from pathlib import Path

import cv2
import numpy as np
import onnx
import torch
from dataset import pixels, rows
from features import CODES, normalize, rectify
from models import Faces, Finder, export, setup
from predict import WEIGHTS
from torch import nn
from train_faces import glyphs, simulate
from train_finder import example, objective, prepare


def load_fused(module, path, size):
    model = onnx.load(path)
    tensors = {
        i.name: torch.from_numpy(onnx.numpy_helper.to_array(i).copy())
        for i in model.graph.initializer
    }
    nodes = iter(n for n in model.graph.node if n.op_type in ("Conv", "Gemm"))
    # The release graphs fold each BN into the preceding conv.
    for path_name, m in list(module.named_modules()):
        if path_name:
            parent_name, _, key = path_name.rpartition(".")
            part = module.get_submodule(parent_name)
            if isinstance(m, nn.BatchNorm2d):
                setattr(part, key, nn.Identity())
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                node = next(nodes)
                w, b = (tensors[x] for x in node.input[1:])
                if w.shape != m.weight.shape or b.shape != (w.shape[0],):
                    raise ValueError("模型层次不匹配")
                m.weight = nn.Parameter(w)
                m.bias = nn.Parameter(b)
    assert not list(nodes)
    x = torch.randn(2, 3, size, size)
    cvnet = cv2.dnn.readNetFromONNX(str(path))
    cvnet.setInput(x.numpy())
    np.testing.assert_allclose(
        module(x).detach().numpy(), cvnet.forward(), atol=5e-4, rtol=5e-4
    )
    return module


def shift(img, rng):
    # Optical colour cast, directional blur, sensor compression and shadow.
    if rng.random() < 0.55:
        factors = [rng.uniform(0.7, 1.18) for _ in range(3)]
        img = cv2.transform(img, np.diag(np.float32(factors)))
    if rng.random() < 0.30:
        n = rng.choice((3, 5))
        k = np.zeros((n, n), np.float32)
        k[n // 2, :] = 1 / n
        img = cv2.filter2D(img, -1, k if rng.random() < 0.5 else k.T)
    if rng.random() < 0.36:
        ok, encoded = cv2.imencode(
            ".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(45, 93)]
        )
        if ok:
            img = cv2.imdecode(encoded, 1)
    return img


def train(root, output, ink, seed=1919, face_steps=1400, finder_steps=1100):
    output.mkdir(parents=True, exist_ok=True)
    device = setup(seed)
    cv2.setNumThreads(1)
    rng = random.Random(seed)
    gen = np.random.default_rng(seed)
    training = list(rows(root, "train"))
    data = [prepare(pixels(root, r), r) for r in training]
    source = [
        (CODES.index(t["code"]), rectify(im, t["quad"]))
        for r, (im, *_) in zip(training, data, strict=True)
        for t in r["objects"]
        if t["code"] and t["visible"] >= 76
    ]
    extra = [
        (
            i,
            cv2.resize(
                cv2.imread(str(ink / (c + ".png"))),
                (64, 64),
                interpolation=cv2.INTER_AREA,
            ),
        )
        for i, c in enumerate(CODES)
    ]
    base = glyphs() + extra * 2
    meta = {
        "seed": seed,
        "device": str(device),
        "walls": sorted({r["wall"] for r in training}),
        "images": len(data),
        "patches": len(source),
        "glyphs": len(base),
        "models": {},
    }
    print(device, len(data), len(source), flush=True)
    for name, net, size, steps, lr in [
        ("faces", Faces(), 32, face_steps, 9e-5),
        ("finder", Finder(), 224, finder_steps, 3e-5),
    ]:
        parent = WEIGHTS / ("v07" if name == "finder" else "") / (name + ".onnx")
        net = load_fused(net, parent, size).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, steps, eta_min=lr * 0.05
        )
        history = []
        for i in range(steps):
            if name == "faces":
                imgs, y = zip(
                    *(
                        simulate(base, source if rng.random() < 0.78 else [], rng, gen)
                        for _ in range(96)
                    )
                )
                x = normalize([shift(im, rng) for im in imgs])
                x += gen.standard_normal(x.shape, dtype=np.float32) * rng.uniform(
                    0.01, 0.22
                )
                loss = nn.functional.cross_entropy(
                    net(torch.from_numpy(x).to(device)), torch.tensor(y, device=device)
                )
            else:
                imgs, y = zip(*(example(data, rng) for _ in range(10)))
                x = np.stack([shift(im, rng) for im in imgs])
                z = net(
                    torch.from_numpy(x).to(device).permute(0, 3, 1, 2).float() / 127.5
                    - 1
                )
                loss = objective(z, torch.from_numpy(np.stack(y)).to(device))[0]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            if i % 100 == 0 or i == steps - 1:
                history.append([i + 1, float(loss.detach())])
                print(name, history[-1], flush=True)
        path = output / (name + ".onnx")
        export(net, path, 3, size)
        meta["models"][name] = {
            "steps": steps,
            "lr": lr,
            "loss": history,
            "base": hashlib.sha256(parent.read_bytes()).hexdigest(),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        (output / "training.json").write_text(
            json.dumps(meta, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "output", "ink"):
        parser.add_argument(name, type=Path)
    train(**vars(parser.parse_args()))
