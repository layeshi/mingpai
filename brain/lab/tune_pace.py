"""Fit separate slopes for expected time, large opponent wins and baseline preferences."""

import sys
from pathlib import Path

import numpy as np
from screen_combined import evaluate
from screen_pace import arm
from tune_blend import select, train


def setup(rule):
    assert rule == "cs"
    base = arm(
        1,
        (-20, 210, -30, -10, 120, 50, 40),
        (40, -25, 150, 20, -30, 40, 250),
        (90, 145, 20, 5, 0, 0, 100),
    )
    width = [
        0,
        0,
        130,
        220,
        140,
        35,
        230,
        80,
        190,
        100,
        105,
        145,
        35,
        170,
        80,
        220,
        60,
        130,
        75,
        30,
        145,
        60,
        155,
        0,
    ]
    return arm(0), base, width, 182800000, 1536, 10, 2091


def reward(rule, rows, plain):
    assert rule == "cs"
    n, w, d, c, h = rows[:, :5].T
    u = 0.25 * n + 1.125 * plain + 1.35 * w - 1.5 * d - 0.15 * c + 3.2 * h
    u -= 4 * np.maximum(0, d - d[0] + 0.001)
    u -= 5 * np.maximum(0, w[0] - 0.0005 - w)
    u -= 4 * np.maximum(0, h[0] + 0.006 - h)
    return u


if __name__ == "__main__":
    binary = Path(sys.argv[1])
    folder = Path("build/b15/pace-fit")
    if len(sys.argv) == 2:
        train(binary, folder, "cs", setup, reward, workers=4)
    else:
        items = select(folder, "cs", setup, reward)
        for mode in [2, 3, 4]:
            w = items[1].copy()
            w[1] = mode
            items.append(w)
        evaluate(
            binary,
            folder.parent / "pace-fit-test",
            "cs",
            182820000,
            8192,
            items,
            workers=4,
        )
