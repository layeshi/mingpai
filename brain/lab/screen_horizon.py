"""Check conditional values against current play over every legal discard."""

import sys
from pathlib import Path

from screen_combined import evaluate
from screen_target_choice import arm as prior
from tune_b15 import Sweep


def arm(
    mode=1,
    win=90,
    high=160,
    loss=260,
    cost=20,
    net=25,
    selfdraw=15,
    bigdraw=120,
    feed=0,
    edge=12,
    need=0,
    cap=0,
):
    return (
        [6, mode, win, high, loss, cost, net, selfdraw, bigdraw, feed, edge, need, cap]
        + [0] * 10
        + [641]
    )


if __name__ == "__main__":
    binary = Path(sys.argv[1])
    root = Path("build/b15")
    anchor = arm(0)
    Sweep(binary, root / "horizon-parity", workers=4).run(
        "cs", 182739900, 24, [prior(), anchor], "same", compare=True, identical=(0, 1)
    )
    items = [
        anchor,
        arm(),
        arm(edge=0),
        arm(edge=25),
        arm(2),
        arm(3),
        arm(net=90, feed=10, edge=20),
        arm(1, 60, 240, 200, 30, 0, 30, 200, 0, 8, 20, 15),
        arm(1, 130, 180, 410, 50, 40, 20, 155, 12, 15, 0, 7),
        arm(1, 100, 350, 260, 35, 40, 0, 120, 10, 10, 12, 8),
    ]
    evaluate(binary, root / "horizon-test", "cs", 182740000, 4096, items, workers=4)
