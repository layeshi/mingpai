"""Measure constrained contextual corrections on a fresh development group."""

import sys
from pathlib import Path

from screen_combined import evaluate
from screen_context import contextual
from tune_condition import reference


def arm(k, high, protect, hit, kong):
    w = contextual(6 + k, high=high)
    w[14], w[17], w[20] = kong, hit, protect
    return w


if __name__ == "__main__":
    items = [
        reference(),
        *[contextual(6 + k) for k in range(6)],
        arm(0, 10, 22, 45, 8),
        arm(1, 0, 30, 80, 5),
        arm(2, 22, 32, 10, 12),
        arm(3, 28, 40, 12, 15),
        arm(4, 45, 45, 0, 20),
    ]
    evaluate(
        Path(sys.argv[1]),
        Path("build/b15/frontier-test"),
        "sc",
        180800000,
        12288,
        items,
    )
