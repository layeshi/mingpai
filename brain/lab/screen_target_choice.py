"""Evaluate learned Changsha reranking across the same legal alternatives."""

import sys
from pathlib import Path

from screen_combined import evaluate
from screen_targets import arm as old
from tune_b15 import Sweep


def arm(
    k=1,
    mode=1,
    win=85,
    high=165,
    loss=300,
    cost=25,
    self_draw=120,
    risk=0,
    expensive=0,
    margin=0,
    prior=0,
    narrow=0,
):
    return (
        [
            6,
            mode,
            win,
            high,
            loss,
            cost,
            self_draw,
            risk,
            expensive,
            margin,
            prior,
            narrow,
        ]
        + [0] * 11
        + [631 + k]
    )


if __name__ == "__main__":
    binary = Path(sys.argv[1])
    root = Path("build/b15")
    anchor = arm(mode=0)
    Sweep(binary, root / "target-choice-parity", workers=4).run(
        "cs",
        182619900,
        24,
        [old(90, 70, 100, 100, 0, 0, 1), anchor],
        "same",
        compare=True,
        identical=(0, 1),
    )
    items = [
        anchor,
        arm(0),
        arm(1),
        arm(2),
        arm(1, 2),
        arm(1, 3),
        arm(1, narrow=1),
        arm(1, 1, 100, 300, 550, 35, 180, 75, 150),
        arm(2, 1, 120, 220, 330, 28, 250, 125, 180, 3, 15),
    ]
    evaluate(
        binary, root / "target-choice-test", "cs", 182620000, 4096, items, workers=4
    )
