"""Training/assessment only. Recover the studio's physical tracks at the V01 capture times."""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from dataset import ROOT, pixels, rows, wall_id
from evaluate import match
from predict import WEIGHTS, Reader

sys.path.insert(0, str(ROOT / "brain/virtual"))
from plan import build_legacy as build
from trajectory import Performance


def snapshot(anim, t):
    state = [anim.state(i, t) for i in range(108)]
    labels = []
    for s, z, _ in state:
        side = (s - anim.seat) % 4 if s >= 0 else None
        k = {"hand": 0, "river": 4, "meld": 8}.get(z)
        labels.append(k + side if k is not None else (12 if z == "wall" else 13))
    return np.array([v[2] for v in state]), np.array(labels)


def pose(views):
    _x, _y, _z, pitch, yaw, roll = views.T

    def rz(a):
        c = np.cos(a)
        s = np.sin(a)
        o = np.zeros_like(a)
        i = np.ones_like(a)
        return np.stack([c, -s, o, s, c, o, o, o, i], 1).reshape(-1, 3, 3)

    rx = rz(np.radians(90 - pitch))[:, [2, 0, 1]][:, :, [2, 0, 1]]
    return views[:, :3], rz(-np.radians(yaw)) @ rx @ rz(np.radians(roll))


def project(states, views, scale):
    eye, R = pose(views)
    rx, rz = states[:, :, 3], states[:, :, 4]
    x = np.stack([np.cos(rz), np.sin(rz), np.zeros_like(rx)], 2)
    z = np.stack([np.sin(rz) * np.sin(rx), -np.cos(rz) * np.sin(rx), np.cos(rx)], 2)
    y = np.cross(z, x)
    pos = states[:, :, :3]
    back = ((eye[:, None] - pos) * y).sum(-1) > 0
    # Both sets use the same cap depth. Only the front follows the body scale.
    depth = np.where(back, 1.11, -1.11 * scale[:, None])
    face = pos + y * depth[:, :, None]
    corners = (
        face[:, :, None]
        + (
            x[:, :, None] * np.array([-1, 1, 1, -1])[None, None, :, None] * 1.515
            + z[:, :, None] * np.array([1, 1, -1, -1])[None, None, :, None] * 2.1
        )
        * scale[:, None, None, None]
    )
    camera = np.einsum("ntki,nij->ntkj", corners - eye[:, None, None], R)
    projected = camera[:, :, :, :2] * np.array([-0.6, 0.6]) / np.minimum(
        -1e-3, camera[:, :, :, 2:]
    ) + np.array([0.5, 0.28125])
    return projected * 1152, back


def prepare(root, group, output, finder=WEIGHTS / "finder.onnx"):
    cv2.setNumThreads(4)
    reader = Reader(finder=finder)
    meta = json.loads((root / "manifest.json").read_text())
    scene = {w["wall"]: w for w in meta["walls"]}
    state = []
    labels = []
    views = []
    scales = []
    keys = []
    examples = []
    previous = None
    for r in rows(root, group):
        key = r["wall"]
        if previous != key:
            cfg = scene[key]["config"]
            plan = build(cfg)
            if wall_id(plan["record"]["wall"]) != key:
                raise ValueError("牌墙错误")
            anim = Performance(plan)
            previous = key
            print(group, cfg["seed"], flush=True)
        im = pixels(root, r)
        if im.shape[:2] != (648, 1152):
            raise ValueError("需要 V01 1152x648 样本")
        det = reader.read(im)
        st, lab = snapshot(anim, r["time"])
        v = anim.view(r["time"])
        scale = 38 / 42 if cfg["style"] == "ocean" else 1
        q, _b = project(st[None], v[None], np.array([scale]))
        cent = q[0].mean(1)
        truth = []
        for o in r["objects"]:
            k = int(np.argmin(np.linalg.norm(cent - np.mean(o["quad"], 0), axis=1)))
            if np.abs(q[0, k] - o["quad"]).max() > 0.012:
                raise ValueError((r["name"], k, "投影不符"))
            truth.append(dict(o, index=k, label=int(lab[k])))
        links = match(truth, det)
        examples.append(
            {
                "name": r["name"],
                "wall": key,
                "truth": truth,
                "predictions": det,
                "links": list(links.items()),
            }
        )
        state.append(st)
        labels.append(lab)
        views.append(v)
        scales.append(scale)
        keys.append(key)
    np.savez_compressed(
        output.with_suffix(".npz"),
        state=state,
        labels=labels,
        views=views,
        scales=scales,
        keys=keys,
    )
    output.with_suffix(".json").write_text(json.dumps(examples, separators=(",", ":")))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("group", choices=["train", "validation", "test"])
    p.add_argument("output", type=Path)
    p.add_argument("--finder", type=Path, default=WEIGHTS / "finder.onnx")
    args = p.parse_args()
    prepare(**vars(args))
