"""Learn the cost of first calls, pair splits and early loss of a dominant suit."""

import sys
from pathlib import Path

import numpy as np
from screen_combined import evaluate
from screen_mates import arm as prior
from tune_b15 import Sweep
from tune_blend import select, train


def arm(mode=1):
    w = prior(3, 100, 600)
    w[9:] = [7, 3, 7, -2, -2, 4, 6, 7, -1, 0, 10, 16, 75, mode, 741]
    return w


def setup(rule):
    assert rule == "cs"
    width = [0] * 9 + [9, 6, 8, 6, 4, 7, 10, 7, 6, 6, 15, 0, 100, 0, 0]
    return arm(0), arm(), width, 183040000, 1536, 8, 8371


def reward(rule, rows, plain):
    assert rule == "cs"
    n, w, d, c, h = rows[:, :5].T
    score = 0.26 * n + 1.18 * plain + 1.8 * w - 2.15 * d - 0.3 * c + 3.5 * h
    score -= 4 * np.maximum(0, d - d[0] + 0.001)
    score -= 5 * np.maximum(0, w[0] + 0.001 - w)
    score -= 5 * np.maximum(0, h[0] + 0.005 - h)
    return score


if __name__ == "__main__":
    binary = Path(sys.argv[1])
    root = Path("build/b15")
    folder = root / "closed-fit"
    if len(sys.argv) == 2:
        Sweep(binary, root / "closed-parity", workers=4).run(
            "cs",
            183039900,
            24,
            [prior(3, 100, 600), arm(0)],
            "same",
            compare=True,
            identical=(0, 1),
        )
        train(binary, folder, "cs", setup, reward, workers=4)
    else:
        items = select(folder, "cs", setup, reward)
        for change in ("play", "call", "narrow", "risk", "no_chow"):
            w = items[1].copy()
            if change == "play":
                w[22] = 2
            elif change == "call":
                w[22] = 3
            elif change == "narrow":
                w[20] = 0
            elif change == "risk":
                w[21] += 150
            else:
                w[14] = w[15] = 0
            items.append(w)
        evaluate(
            binary, root / "closed-fit-test", "cs", 183060000, 8192, items, workers=4
        )
