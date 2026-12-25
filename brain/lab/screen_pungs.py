"""Compare a full all-pung continuation forecast to the previous single-tile estimates."""

import sys
from pathlib import Path

from screen_combined import evaluate
from screen_mates import arm as prior
from tune_b15 import Sweep


def arm(
    win=250,
    self_draw=500,
    ordinary=0,
    loss=0,
    high=0,
    net=0,
    cost=0,
    chow=0,
    cap=18,
    risk=0,
    mode=1,
    pairs=2,
    closed=0,
):
    w = prior(3, 100, 600)
    w[9:] = [
        win,
        self_draw,
        ordinary,
        loss,
        high,
        net,
        cost,
        chow,
        cap,
        risk,
        mode,
        pairs,
        closed,
        0,
        751,
    ]
    return w


if __name__ == "__main__":
    root = Path("build/b15")
    binary = Path(sys.argv[1])
    anchor = arm(mode=0)
    Sweep(binary, root / "pungs-parity", workers=4).run(
        "cs",
        183079900,
        24,
        [prior(3, 100, 600), anchor],
        "same",
        compare=True,
        identical=(0, 1),
    )
    items = [
        anchor,
        arm(),
        arm(mode=2),
        arm(mode=3, chow=65),
        arm(450, 900, pairs=3, cap=25),
        arm(280, 540, 0, 130, 160, 0, 0, 45, 15, 70),
        arm(280, 540, 0, 130, 160, 0, 300, 45, 15, 70),
        arm(0, 0, 0, 0, 0, 160, 0, 0, 12, 80),
        arm(150, 300, 120, 50, 50, 0, 0, 35, 12, 75, 1, 2, 1),
        arm(0, 0, chow=130, mode=3),
        arm(-120, -240, chow=-35),
    ]
    evaluate(binary, root / "pungs-test", "cs", 183080000, 4096, items, workers=4)
