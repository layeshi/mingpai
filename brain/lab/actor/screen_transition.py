"""Compare the value policy and two fixed priors on complete games."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from screen_combined import evaluate
from screen_contrast import parent
from tune_b15 import Sweep


def arm(
    mode=1, win=100, high=280, loss=400, cost=40, draw=0, big=100, prior=4, keep=10
):
    return [6, mode, win, high, loss, cost, draw, big, prior, keep] + [0] * 13 + [794]


if __name__ == "__main__":
    root = Path("build/b15")
    binary = Path(sys.argv[1])
    anchor = arm(0)
    Sweep(binary, root / "transition-parity", workers=4).run(
        "cs", 183499900, 24, [parent(), anchor], "same", compare=True, identical=(0, 1)
    )
    items = [
        anchor,
        arm(prior=0, keep=0),
        arm(),
        arm(keep=25),
        arm(mode=2),
        arm(mode=3),
        arm(high=500, loss=550, big=220, keep=14),
        arm(win=80, high=400, loss=460, cost=65, prior=1, keep=5),
    ]
    evaluate(binary, root / "transition-test", "cs", 183500000, 4096, items, workers=6)
