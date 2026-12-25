"""Only change the response to an immediately winnable Changsha discard."""

import json
import sys
from pathlib import Path

from screen_combined import evaluate
from train_regional import ROOT
from tune_b15 import Sweep


def arm(k, mode=1, win=50, high=120, risk=200, cost=10, edge=0):
    return [6, mode, win, high, risk, cost, edge] + [0] * 16 + [571 + k]


if __name__ == "__main__":
    binary = Path(sys.argv[1])
    root = Path("build/b15")
    old = json.loads(
        (ROOT / "evidence/b15/opportunity-test/comparison.json").read_text()
    )["items"][3]
    anchor = arm(0, 0)
    probe = Sweep(binary, root / "accept-parity", workers=4)
    probe.run(
        "cs", 182499900, 24, [old, anchor], "same", compare=True, identical=(0, 1)
    )
    items = [
        anchor,
        arm(0),
        arm(1),
        arm(2),
        arm(1, 2),
        arm(1, 3),
        arm(0, 1, 0, 0, 0, 0),
        arm(1, 1, 0, 0, 0, 0, 12),
        arm(2, 1, 150, 300, 400, 25),
    ]
    evaluate(binary, root / "accept-test", "cs", 182500000, 4096, items, workers=4)
