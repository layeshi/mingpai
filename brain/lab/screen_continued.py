"""Evaluate the second on-policy iteration on new Sichuan development walls."""

from pathlib import Path
import sys
from tune_b15 import Sweep
from screen_combined import evaluate
from tune_condition import reference


def choice(k, amount=100, high=0, risk=0, win=0):
    w = reference()[:5] + [4500 + k] + [0] * 18
    w[8:11] = [win, high, risk]
    w[22] = amount
    return w


if __name__ == "__main__":
    binary = Path(sys.argv[1])
    root = Path("build/b15")
    prior = choice(1, 0)
    check = Sweep(binary, root / "continued-parity")
    check.run(
        "sc",
        180679900,
        24,
        [reference(), prior],
        "equivalent",
        compare=True,
        identical=(0, 1),
    )
    items = [
        prior,
        *[choice(i) for i in range(1, 7)],
        choice(7, 60, 165, 430, 45),
        choice(7, 85, 220, 475, 60),
        choice(8, 70, 190, 450, 55),
    ]
    evaluate(binary, root / "continued-test", "sc", 180680000, 12288, items)
