"""Late-hand decisions with common earlier play and terminal scoring."""

import json
import sys
from pathlib import Path

from screen_combined import evaluate
from train_regional import ROOT
from tune_b15 import Sweep


def arm(k, share=100, limit=20, win=0, high=0, loss=0, cost=0, check=0):
    return [
        4700,
        100,
        70,
        350,
        160,
        5201 + k,
        share,
        limit,
        win,
        high,
        loss,
        cost,
        0,
        check,
    ] + [0] * 10


if __name__ == "__main__":
    binary = Path(sys.argv[1])
    root = Path("build/b15")
    old = json.loads((ROOT / "evidence/b15/open-four-pooled.json").read_text())[
        "weights"
    ]
    anchor = arm(0, 0)
    parity = Sweep(binary, root / "closing-parity")
    parity.run(
        "sc", 182179900, 24, [old, anchor], "same", compare=True, identical=(0, 1)
    )
    items = [
        anchor,
        *[arm(i) for i in range(6)],
        arm(4, 65, 12),
        arm(2, 70, 16),
        arm(5, 90, 20, 20, 35, 40, 12, 23),
        arm(3, 120, 20, 4, 10, 32, 15, 5),
    ]
    evaluate(binary, root / "closing-test", "sc", 182180000, 24576, items)
