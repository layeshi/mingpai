"""Search joint Sichuan priorities on whole games with a single fixed exchange."""

import json
import sys
from pathlib import Path

import numpy as np
from screen_combined import evaluate
from train_regional import ROOT
from tune_blend import select, train


def setup(rule):
    assert rule == "sc"
    anchor = json.loads((ROOT / "evidence/b15/open-four-pooled.json").read_text())[
        "weights"
    ]
    base = anchor[:6] + [6, 6, 8, 12, 18, 3, 6, 5, 6, 6, 8, 55, 24, 14, 20, 0, 100, 78]
    span = [0] * 8 + [19, 32, 32, 12, 0, 17, 14, 0, 24, 53, 38, 30, 26, 0, 35, 42]
    assert len(span) == len(base) == 24
    return anchor, base, span, 182100000, 3072, 12, 1547


def reward(rule, rows, unused):
    n, w, d, c, h = rows[:, :5].T
    u = n + 0.65 * w - 3.0 * d - 0.23 * c + 1.65 * h
    u -= 6.0 * np.maximum(0, d - d[0] + 0.003)
    u -= 3.8 * np.maximum(0, h[0] + 0.002 - h)
    u -= 3.0 * np.maximum(0, w[0] - 0.0025 - w)
    u -= 0.45 * np.maximum(0, c - c[0])
    return u


if __name__ == "__main__":
    root = Path("build/b15")
    binary = Path(sys.argv[1])
    folder = root / "payments"
    if len(sys.argv) == 2:
        base = setup("sc")[0]
        prior = base.copy()
        prior[6] = prior[7] = prior[12] = prior[15] = 6
        train(binary, folder, "sc", setup, reward, prior)
    else:
        items = select(folder, "sc", setup, reward)
        items.append(
            np.rint(json.loads((folder / "update-2.json").read_text())["center"])
            .astype(int)
            .tolist()
        )
        for i in [1, 2]:
            w = items[i].copy()
            w[17] += 30
            w[18] += 20
            w[9] += 10
            items.append(w)
        evaluate(binary, root / "payments-test", "sc", 182140000, 32768, items)
