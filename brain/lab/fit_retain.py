"""Predict the probability and cost of giving up an immediate Sichuan win."""

import json
from pathlib import Path
from time import monotonic

from fit_threat import check, digest, np, optimize, save
from train_temporal import read


def train(root):
    start = monotonic()
    folder = root / "sc-accept"
    out = root / "retain"
    out.mkdir()
    meta = json.loads((folder / "scAccept.json").read_text())
    beta = np.asarray(meta["controls"])
    parts = [[], []]
    for path, held in read(folder):
        check(out, start)
        a = np.fromfile(path, "f").reshape(-1, 288)
        x = a[:, :256]
        delta = a[:, 256:264]
        net = delta[:, 0] + a[:, 264::8] @ beta[:, 0]
        targets = np.column_stack(
            [
                1 + delta[:, 1],
                x[:, 224] + delta[:, 2],
                delta[:, 3],
                delta[:, 4] > 0,
                delta[:, 7],
                delta[:, 5] > 0,
                net / (2 * x[:, 8] * 4),
                delta[:, 4] / 3,
            ]
        )
        if (
            not np.isin(targets[:, :6], [0, 1]).all()
            or not np.isfinite(targets).all()
            or (x[:, 42] * targets[:, 2]).any()
        ):
            raise ValueError(path)
        parts[int(held)].append(np.column_stack([x, targets]).astype("f"))
    data, dev = (np.vstack(p) for p in parts)
    assert len(data) == sum(g["train"] for g in meta["groups"])
    assert len(dev) == sum(g["held"] for g in meta["groups"])
    save(
        out / "plan.json",
        {
            "samples": digest(folder / "samples.json"),
            "prior": digest(folder / "scAccept.json"),
            "train": len(data),
            "held": len(dev),
            "epochs": 20,
        },
    )
    optimize(data, dev, "scRetain", out, start)
    save(out / "done.json", {"seconds": monotonic() - start})


if __name__ == "__main__":
    train(Path("build/b15"))
