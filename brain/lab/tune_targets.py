"""Tune large-hand potential on full Changsha games with matched opponents."""

import sys
from pathlib import Path

import numpy as np
from screen_combined import evaluate
from screen_targets import arm
from tune_blend import select, train


def setup(rule):
    assert rule == "cs"
    anchor = arm(90, 70, 100, 100)
    start = arm(112, 100, 90, 101, 1, 15, 1, 240, 255)
    widths = [0, 70, 75, 65, 17, 0, 8, 0, 125, 185] + [0] * 14
    return anchor, start, widths, 182570000, 1536, 9, 8095


def reward(rule, rows, plain):
    assert rule == "cs"
    n, win, loss, cost, high = rows[:, :5].T
    payoff = 0.24 * n + 1.14 * plain + win - 3 * loss - 0.39 * cost + 2.25 * high
    payoff -= 4 * np.maximum(0, loss - loss[0] + 0.004)
    payoff -= 4 * np.maximum(0, win[0] - 0.002 - win)
    payoff -= 4 * np.maximum(0, high[0] + 0.003 - high)
    return payoff


if __name__ == "__main__":
    binary = Path(sys.argv[1])
    folder = Path("build/b15/target-fit")
    if len(sys.argv) == 2:
        train(binary, folder, "cs", setup, reward, workers=4)
    else:
        items = select(folder, "cs", setup, reward)
        for slot in [5, 7, 8]:
            w = items[1].copy()
            w[slot] = 0 if slot != 8 else w[slot] + 220
            items.append(w)
        items.append(arm(90, 70, 100, 100, 0, 0, 1, 250, 350))
        evaluate(
            binary,
            folder.parent / "target-fit-test",
            "cs",
            182590000,
            8192,
            items,
            workers=4,
        )
