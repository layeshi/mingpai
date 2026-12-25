"""Test the effect of scoring legal actions outside the original policies' choices."""

import json
import sys
from pathlib import Path

from screen_combined import evaluate
from train_regional import ROOT
from tune_b15 import Sweep


def arm(share, wide=False, penalty=0, win=115, high=280, loss=385, immediate=0):
    w = [6, share, win, high, loss, 25, 20, 75, 22] + [0] * 15
    w[11] = immediate
    w[18:20] = [penalty, int(wide)]
    w[23] = 561
    return w


if __name__ == "__main__":
    binary = Path(sys.argv[1])
    root = Path("build/b15")
    old = json.loads(
        (ROOT / "evidence/b15/opportunity-test/comparison.json").read_text()
    )["items"][3]
    anchor = arm(0)
    probe = Sweep(binary, root / "diverse-parity")
    probe.run(
        "cs", 181949900, 24, [old, anchor], "unchanged", compare=True, identical=(0, 1)
    )
    items = [
        anchor,
        arm(25),
        arm(55),
        arm(100),
        arm(0, True, 4),
        arm(25, True, 4),
        arm(55, True, 6),
        arm(100, True, 8),
        arm(65, True, 4, 115, 420, 490, 70),
        arm(45, False, 0, 85, 400, 470, 80),
    ]
    evaluate(binary, root / "diverse-test", "cs", 181950000, 4096, items, workers=4)
