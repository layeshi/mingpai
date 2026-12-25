"""Tune the incremental risk response around the strongest repeated Sichuan blend."""

import json
from pathlib import Path
import sys

import numpy as np
from screen_combined import evaluate
from train_regional import ROOT
from tune_blend import train, select


def reference():
    a = json.loads((ROOT / "evidence/b15/blend-test-sc/comparison.json").read_text())[
        "items"
    ][4]
    assert a == [
        100,
        100,
        70,
        350,
        160,
        4300,
        69,
        51,
        32,
        7,
        -7,
        -9,
        17,
        1,
        22,
        6,
        -8,
        4,
        12,
        57,
        54,
        6,
        26,
        53,
    ]
    return a


def setup(rule):
    assert rule == "sc"
    anchor = reference()[:5] + [4400] + [0] * 18
    initial = anchor[:6] + [
        8,
        22,
        12,
        6,
        8,
        2,
        26,
        12,
        8,
        21,
        14,
        5,
        12,
        10,
        0,
        0,
        0,
        13,
    ]
    spread = [0] * 6 + [
        18,
        37,
        36,
        13,
        16,
        12,
        35,
        50,
        44,
        32,
        24,
        18,
        50,
        60,
        11,
        5,
        7,
        18,
    ]
    return anchor, initial, spread, 180600000, 3072, 12, 197


def reward(rule, rows, unused):
    n, w, d, cost, h = rows[:, :5].T
    score = n + 0.45 * w - 2.6 * d - 0.12 * cost + h
    score -= 5.0 * np.maximum(0, d - d[0] + 0.0037)
    score -= 3.5 * np.maximum(0, h[0] + 0.0018 - h)
    score -= 3.0 * np.maximum(0, w[0] - 0.0005 - w)
    score -= 0.2 * np.maximum(0, cost - cost[0])
    return score


if __name__ == "__main__":
    binary = Path(sys.argv[1])
    root = Path("build/b15")
    folder = root / "condition"
    if len(sys.argv) == 2:
        train(binary, folder, "sc", setup, reward, reference())
    else:
        evaluate(
            binary,
            root / "condition-test",
            "sc",
            180650000,
            16384,
            select(folder, "sc", setup, reward),
        )
