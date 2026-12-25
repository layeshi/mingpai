"""Compare legal early commitments to a single suit against the paired ranking."""

import sys
from pathlib import Path

from screen_combined import evaluate
from screen_target_choice import arm as prior
from tune_b15 import Sweep


def arm(cards=7, pairs=2, turns=5, risk=60, mode=7, slack=1):
    return [6, cards, pairs, turns, risk, mode, slack] + [0] * 16 + [681]


if __name__ == "__main__":
    binary = Path(sys.argv[1])
    root = Path("build/b15")
    anchor = arm(0)
    Sweep(binary, root / "flush-parity", workers=4).run(
        "cs", 182859900, 24, [prior(), anchor], "same", compare=True, identical=(0, 1)
    )
    items = [
        anchor,
        arm(),
        arm(8),
        arm(9),
        arm(7, 2, 5, 40, 1),
        arm(7, 2, 5, 60, 2),
        arm(7, 2, 5, 60, 4),
        arm(7, 3, 4, 110, 7),
        arm(8, 3, 6, 40, 3),
        arm(7, 2, 6, 35, 7, 0),
    ]
    evaluate(binary, root / "flush-test", "cs", 182860000, 4096, items, workers=4)
