"""Limit the number and quality of ordinary outs sacrificed for a flush."""

import sys
from pathlib import Path

from screen_combined import evaluate
from screen_target_choice import arm as prior
from tune_b15 import Sweep


def arm(
    cards=7, pairs=2, turns=5, outs=75, extra=10, risk=45, loss=30, gain=0, edge=15
):
    return (
        [6, cards, pairs, turns, outs, extra, risk, loss, gain, edge] + [0] * 13 + [682]
    )


if __name__ == "__main__":
    root = Path("build/b15")
    binary = Path(sys.argv[1])
    anchor = arm(0)
    Sweep(binary, root / "flexible-parity", workers=4).run(
        "cs", 182879900, 24, [prior(), anchor], "same", compare=True, identical=(0, 1)
    )
    items = [
        anchor,
        arm(),
        arm(8),
        arm(9),
        arm(7, 3, 4, 50, 25, 75, 65, 0, 25),
        arm(7, 2, 5, 100, 5, 25, 20, 5, 0),
        arm(7, 3, 5, 90, 12, 40, 35, 10, 10),
        arm(7, 2, 4, 60, 10, 45, 45, 25, 20),
    ]
    evaluate(binary, root / "flexible-test", "cs", 182880000, 4096, items, workers=4)
