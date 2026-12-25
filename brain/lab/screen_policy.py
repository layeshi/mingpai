"""Assess learned scoring on fresh Sichuan walls, with the generating policy as control."""

import sys
from pathlib import Path

import numpy as np
from screen_combined import evaluate
from select_b15 import select
from tune_b15 import Sweep


def case(index, share=100, loss=565, high=130, win=65, risk=0, cost=12):
    return [
        100,
        100,
        70,
        350,
        160,
        4000 + index,
        5,
        15,
        win,
        high,
        loss,
        cost,
        0,
        10,
        15,
        0,
        risk,
        0,
        0,
        0,
        0,
        0,
        share,
        0,
    ]


if __name__ == "__main__":
    root = Path("build/b15")
    binary = Path(sys.argv[1])
    teacher = select(root / "tune-sc", "sc")[2]
    verify = Sweep(binary, root / "teacher-parity")
    rows = verify.run(
        "sc",
        180339900,
        32,
        [teacher, case(1, 0)],
        "unchanged",
        compare=True,
        identical=(0, 1),
    )
    if not np.array_equal(rows[0], rows[1]):
        raise ValueError("teacher changed")
    items = [
        case(1, 0),
        case(1),
        case(2),
        case(3),
        case(2, 55),
        case(2, 80, 650, 155, 85, 45),
        case(1, 50, 670, 155, 70, 40),
        case(3, 80, 670, 155, 70, 40),
    ]
    evaluate(binary, root / "postpolicy", "sc", 180340000, 8192, items)
