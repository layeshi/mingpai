"""Try different preferences for keeping a Sichuan win or waiting."""

import json
import sys
from pathlib import Path

from screen_combined import evaluate
from train_regional import ROOT
from tune_b15 import Sweep


def arm(k, mode=1, win=30, high=45, loss=100, cost=8, margin=0, stable=0, shape=0):
    w = [
        4700,
        100,
        70,
        350,
        160,
        5301 + k,
        mode,
        win,
        high,
        loss,
        cost,
        margin,
        stable,
    ] + [0] * 11
    w[21] = shape
    return w


if __name__ == "__main__":
    root = Path("build/b15")
    binary = Path(sys.argv[1])
    old = json.loads((ROOT / "evidence/b15/open-five-pooled.json").read_text())[
        "weights"
    ]
    anchor = arm(0, 0)
    Sweep(binary, root / "sc-accept-parity", workers=4).run(
        "sc", 182379900, 24, [old, anchor], "same", compare=True, identical=(0, 1)
    )
    items = [
        anchor,
        arm(0),
        arm(1),
        arm(2),
        arm(1, 2),
        arm(1, 3),
        arm(1, 4),
        arm(1, 5),
        arm(1, 1, 0, 0, 0, 0),
        arm(1, 1, 45, 85, 180, 15, 0, 6),
        arm(1, 1, 40, 65, 140, 12, 0, 3, 106),
        arm(2, 1, 12, 25, 90, 10, 0, 6, 106),
    ]
    evaluate(binary, root / "sc-accept-test", "sc", 182380000, 24576, items, workers=4)
