"""Adjust paired decisions by time to an opponent win and risk of a large hand."""

import sys
from pathlib import Path

from screen_combined import evaluate
from screen_target_choice import arm as prior
from tune_b15 import Sweep


def arm(
    mode=1, slope=(-125, 270, -105, -15, 150, 0, 0), danger=(0,) * 7, offset=(0,) * 7
):
    return [6, mode, *slope, *danger, *offset, 661]


if __name__ == "__main__":
    binary = Path(sys.argv[1])
    root = Path("build/b15")
    anchor = arm(0)
    Sweep(binary, root / "pace-parity", workers=4).run(
        "cs", 182779900, 24, [prior(), anchor], "same", compare=True, identical=(0, 1)
    )
    caution = (80, -65, 170, 30, -80, 50, 225)
    active = (110, 190, -120, -10, 50, 0, 0)
    bias = (65, 165, 35, 0, 0, 0, 100)
    items = [
        anchor,
        arm(),
        arm(2),
        arm(3),
        arm(4),
        arm(1, active),
        arm(1, (0,) * 7, caution),
        arm(1, danger=caution, offset=bias),
        arm(1, active, caution, bias),
        arm(1, (-60, 400, 125, 0, 210, 125, 110), caution, bias),
    ]
    evaluate(binary, root / "pace-test", "cs", 182780000, 4096, items, workers=4)
