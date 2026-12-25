"""Jointly fit tile retention, attack and defense on full Changsha games."""

import sys
from pathlib import Path

import numpy as np
from screen_combined import evaluate
from screen_eyes import arm
from tune_blend import select, train


def setup(rule):
    assert rule == "cs"
    base = arm(0, 130, 0, 0, 2, 85, 360, 12)
    base[11:18] = [30, 130, 85, 10, 75, 25, 55]
    width = [
        0,
        0,
        85,
        225,
        70,
        170,
        95,
        0,
        0,
        4,
        125,
        65,
        130,
        110,
        28,
        90,
        70,
        140,
        4,
        0,
        0,
        0,
        0,
        0,
    ]
    return arm(), base, width, 182960000, 1536, 8, 3167


def reward(rule, rows, plain):
    assert rule == "cs"
    net, win, deal, cost, high = rows[:, :5].T
    score = 0.32 * net + 1.02 * plain + 1.7 * win + 3 * high - 1.8 * deal - 0.2 * cost
    score -= 5 * np.maximum(0, deal - deal[0] + 0.002)
    score -= 5 * np.maximum(0, win[0] + 0.001 - win)
    score -= 6 * np.maximum(0, high[0] + 0.005 - high)
    return score


if __name__ == "__main__":
    binary = Path(sys.argv[1])
    folder = Path("build/b15/eyes-fit")
    if len(sys.argv) == 2:
        train(binary, folder, "cs", setup, reward, workers=4)
    else:
        items = select(folder, "cs", setup, reward)
        for change in ("pairs", "risk", "defend", "without_eyes"):
            w = items[1].copy()
            if change == "pairs":
                w[1] = 3
            elif change == "risk":
                w[19] = 5
            elif change == "defend":
                w[13] += 80
                w[16] += 40
            else:
                w[9] = w[10] = w[18] = 0
            items.append(w)
        evaluate(
            binary,
            folder.parent / "eyes-fit-test",
            "cs",
            182980000,
            8192,
            items,
            workers=4,
        )
