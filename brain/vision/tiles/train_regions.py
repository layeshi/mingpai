"""Train the set model using V01 training walls only, with additional geometric views."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from dataset import split
from models import setup
from region_data import project
from regions import Regions, geometry
from torch import nn
from torch.nn import functional as F


class Layout(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.ModuleList(
            [
                nn.Linear(a, b)
                for a, b in [
                    (15, 64),
                    (64, 48),
                    (159, 96),
                    (96, 48),
                    (159, 96),
                    (96, 64),
                    (64, 16),
                ]
            ]
        )

    def forward(self, x, mask):
        def layer(i, t):
            return F.relu(self.net[i](t))

        def context(z):
            z = z * mask
            mean = z.sum(1, keepdim=True) / mask.sum(1, keepdim=True).clamp_min(1)
            peak = z.amax(1, keepdim=True)
            return torch.cat((x, z, mean.expand_as(z), peak.expand_as(z)), dim=2)

        a = layer(1, layer(0, x))
        b = layer(3, layer(2, context(a)))
        c = layer(5, layer(4, context(b)))
        return self.net[6](c)


def load(base, rng, copies=36):
    d = np.load(base.with_suffix(".npz"), allow_pickle=False)
    data = json.loads(base.with_suffix(".json").read_text())
    assert len(data) == len(d["state"])
    if any(split(key) != "train" for key in d["keys"]):
        raise ValueError("训练集混入其他分组")
    states = d["state"]
    labs = d["labels"]
    scales = d["scales"]
    views = d["views"]
    q = np.zeros((len(data), 108, 4, 2), np.float32)
    back = np.zeros((len(data), 108), bool)
    valid = np.zeros((len(data), 108), bool)
    for j, row in enumerate(data):
        if row["wall"] != d["keys"][j]:
            raise ValueError("输入错位")
        for i, h in row["links"]:
            truth = row["truth"][i]
            k = truth["index"]
            det = row["predictions"][h]
            q[j, k] = det["quad"]
            back[j, k] = det["surface"] == "back"
            valid[j, k] = True
    original = geometry(q, back, 1152, 648)
    xs = [original]
    ms = [valid]
    for _ in range(copies):
        v = views.copy()
        v += rng.normal(size=v.shape) * [1.5, 1.5, 1.5, 5, 8, 1.6]
        quad, backs = project(states, v, scales)
        centres = quad.mean(2)
        edge = quad[:, :, 1:] - quad[:, :, :-1]
        area = np.abs(
            edge[:, :, 0, 0] * edge[:, :, 1, 1] - edge[:, :, 0, 1] * edge[:, :, 1, 0]
        )
        visible = (
            ((centres > [3, 3]) & (centres < [1149, 645])).all(-1)
            & (area > 185)
            & (area < 6200)
        )
        # Lower stacks and surfaces behind other tiles are often hidden.
        visible &= valid | (rng.random(valid.shape) < 0.13)
        visible &= rng.random(valid.shape) > 0.06
        noise = rng.uniform(0.4, 1.7, size=(*valid.shape, 1, 1))
        quad += (
            rng.normal(size=quad.shape) * noise
            + rng.normal(size=(*valid.shape, 1, 2)) * 0.5
        )
        xs.append(geometry(quad, backs, 1152, 648))
        ms.append(visible)
    return (
        np.concatenate(xs),
        np.concatenate(ms),
        labs,
        states[:, :, :2].astype(np.float32) / 35,
    )


def run(base, out, steps):
    seed = 45107
    device = setup(seed)
    rng = np.random.default_rng(seed)
    x, m, labels, pos = load(base, rng)
    n = len(labels)
    print(device, len(x), m.sum(), flush=True)
    x, m, labels, pos = [
        torch.from_numpy(a).to(device) for a in [x, m.astype(np.float32), labels, pos]
    ]
    net = Layout().to(device)
    opt = torch.optim.AdamW(net.parameters())
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 0.003, steps, pct_start=0.12)
    for i in range(steps):
        j = rng.integers(n, len(x), size=40)
        j[:12] = rng.integers(0, n, size=12)
        j = torch.as_tensor(j, device=device)
        mask = m[j] * (torch.rand_like(m[j]) > 0.035)
        features = x[j] + torch.randn_like(x[j]) * 0.018
        y = net(features, mask.unsqueeze(-1))
        gt = labels[j % n]
        ce = F.cross_entropy(
            y[:, :, :14].reshape(-1, 14), gt.flatten(), reduction="none"
        ).reshape_as(mask)
        distance = F.smooth_l1_loss(
            y[:, :, 14:], pos[j % n], beta=0.05, reduction="none"
        ).sum(-1)
        loss = ((ce + distance * 1.8) * mask).sum() / mask.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if i % 400 == 0:
            print(
                i,
                loss.item(),
                float(
                    (((y[:, :, :14].argmax(-1) == gt) * mask).sum() / mask.sum()).item()
                ),
                flush=True,
            )
    net.eval().cpu()
    params = {}
    for i, l in enumerate(net.net):
        params["w" + str(i)] = l.weight.detach().numpy().T
        params["b" + str(i)] = l.bias.detach().numpy()
    np.savez_compressed(out, **params)
    val = x[0].cpu()[m[0].cpu() > 0]
    ref = net(val[None], torch.ones((1, len(val), 1)))[0].detach()
    p, v = Regions(out).forward(val.numpy())
    np.testing.assert_allclose(p, ref[:, :14].softmax(-1).numpy(), atol=1e-4)
    np.testing.assert_allclose(v, ref[:, 14:].numpy() * 35, atol=0.001)
    print("export parity OK")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--steps", type=int, default=4800)
    a = p.parse_args()
    run(a.base, a.out, a.steps)
