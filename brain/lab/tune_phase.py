"""Learn post-swap priorities separately before and during the closing phase."""

import json
import sys
from pathlib import Path

import numpy as np
from screen_closing import arm
from screen_combined import evaluate
from screen_phase import phase
from train_regional import ROOT
from tune_blend import select, train


def setup(rule):
    assert rule == "sc"
    base = phase(2, 70, 1, 3, 60, 0, 53)
    base[8:12] = [8, 15, 18, 5]
    base[13] = 15
    width = [0] * 24
    for i, x in [
        (6, 35),
        (8, 23),
        (9, 35),
        (10, 47),
        (11, 20),
        (13, 33),
        (17, 90),
        (19, 37),
    ]:
        width[i] = x
    return arm(0, 0), base, width, 182270000, 3072, 10, 1574


def reward(rule, rows, unused):
    n, w, d, c, h = rows[:, :5].T
    u = n + 0.42 * w - 2.5 * d - 0.1 * c + 1.75 * h
    u -= 5 * np.maximum(0, d - d[0] + 0.0026)
    u -= 2.7 * np.maximum(0, w[0] - 0.0025 - w)
    u -= 3.6 * np.maximum(0, h[0] + 0.0012 - h)
    return u


if __name__ == "__main__":
    folder = Path("build/b15/phase-fit")
    binary = Path(sys.argv[1])
    if len(sys.argv) == 2:
        old = json.loads((ROOT / "evidence/b15/open-five-pooled.json").read_text())[
            "weights"
        ]
        train(binary, folder, "sc", setup, reward, old, workers=4)
    else:
        items = select(folder, "sc", setup, reward)
        for i in [1, 2]:
            w = items[i].copy()
            w[17] += 30
            w[10] += 33
            w[9] += 20
            items.append(w)
        evaluate(
            binary,
            folder.parent / "phase-fit-test",
            "sc",
            182310000,
            32768,
            items,
            workers=4,
        )
