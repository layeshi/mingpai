"""Fit thresholds for switching between a faster and higher-scoring opening strategy."""

import sys
from pathlib import Path

import numpy as np
from screen_combined import evaluate
from screen_paths import arm
from tune_blend import select, train


def setup(rule):
    assert rule == "cs"
    center = arm(1, 1, 180, 420, 460, 50, 0, 200, 75, 180, -5, 3, 12)
    width = [0, 0, 95, 175, 135, 35, 85, 145, 75, 160, 6, 6, 0] + [0] * 11
    return arm(mode=0), center, width, 183120000, 2048, 10, 9574


def reward(rule, rows, plain):
    assert rule == "cs"
    n, w, d, c, h = rows[:, :5].T
    score = 0.28 * n + 1.1 * plain + 1.6 * w - 1.8 * d - 0.21 * c + 3.2 * h
    score -= 6 * np.maximum(0, w[0] + 0.002 - w)
    score -= 5 * np.maximum(0, d - d[0] + 0.002)
    score -= 6 * np.maximum(0, h[0] + 0.004 - h)
    return score


if __name__ == "__main__":
    root = Path("build/b15")
    binary = Path(sys.argv[1])
    folder = root / "paths-fit"
    if len(sys.argv) == 2:
        train(binary, folder, "cs", setup, reward, workers=6)
    else:
        items = select(folder, "cs", setup, reward)
        items.append(setup("cs")[1])
        for mode in ("discard", "strict", "large", "fast"):
            w = items[1].copy()
            if mode == "discard":
                w[1] = 4
            elif mode == "strict":
                w[12] = 5
            elif mode == "large":
                w[10] -= 4
                w[3] += 120
            else:
                w[11] -= 4
                w[2] += 120
            items.append(w)
        evaluate(
            binary, root / "paths-fit-test", "cs", 183150000, 16384, items, workers=6
        )
