"""Learn preferences over paired targets from matched Changsha settlements."""

import sys
from pathlib import Path

import numpy as np
from screen_combined import evaluate
from screen_target_choice import arm
from tune_blend import select, train


def setup(rule):
    assert rule == "cs"
    base = arm(1, 1, 135, 325, 275, 30, 90, 50, 80, 1, 3)
    width = [0, 0, 98, 200, 140, 35, 245, 95, 250, 3, 12] + [0] * 13
    return arm(), base, width, 182660000, 1536, 10, 11579


def reward(rule, rows, plain):
    assert rule == "cs"
    n, w, d, c, h = rows[:, :5].T
    u = 0.22 * n + 1.17 * plain + 1.1 * w - 1.8 * d - 0.1 * c + 2.4 * h
    u -= 5 * np.maximum(0, d - d[0] + 0.0008)
    u -= 4 * np.maximum(0, w[0] - 0.0006 - w)
    u -= 3 * np.maximum(0, h[0] + 0.0075 - h)
    return u


if __name__ == "__main__":
    binary = Path(sys.argv[1])
    folder = Path("build/b15/choice-fit")
    if len(sys.argv) == 2:
        train(binary, folder, "cs", setup, reward, workers=4)
    else:
        items = select(folder, "cs", setup, reward)
        for i in [1, 2]:
            w = items[i].copy()
            w[3] += 185
            w[2] += 75
            w[4] += 75
            items.append(w)
        w = items[1].copy()
        w[11] = 1
        items.append(w)
        evaluate(
            binary,
            folder.parent / "choice-fit-test",
            "cs",
            182680000,
            8192,
            items,
            workers=4,
        )
