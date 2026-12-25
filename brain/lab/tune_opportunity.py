"""Learn a common set of outcome prices for each level of high-hand opportunity."""

import sys
from pathlib import Path

import numpy as np
from screen_combined import evaluate
from screen_experts import mix
from tune_b15 import Sweep
from tune_blend import select, train


def option(low, mid, high):
    return [6, 100, *low, *mid, *high, 541]


def setup(rule):
    assert rule == "cs"
    base = option(
        [110, 145, 340, 45, 48, 100, 80],
        [78, 252, 305, 33, 45, 125, 65],
        [55, 225, 230, 24, 48, 145, 35],
    )
    width = [0, 0] + [40, 95, 90, 25, 58, 155, 68] * 3 + [0]
    return mix(1), base, width, 181740000, 1536, 8, 1533


def objective(rule, rows, without):
    net, win, loss, cost, high = rows[:, :5].T
    u = (
        0.25 * net
        + 1.12 * without
        + 0.87 * win
        + 1.75 * high
        - 3.5 * loss
        - 0.23 * cost
    )
    u -= 2.6 * np.maximum(0, win[0] + 0.003 - win)
    u -= 4.0 * np.maximum(0, high[0] + 0.002 - high)
    u -= 3.7 * np.maximum(0, loss - loss[0] + 0.005)
    return u


if __name__ == "__main__":
    binary = Path(sys.argv[1])
    root = Path("build/b15")
    folder = root / "opportunity"
    if len(sys.argv) == 2:
        parity = Sweep(binary, root / "opportunity-parity")
        same = mix(1)[2:9]
        parity.run(
            "cs",
            181739900,
            24,
            [mix(1), option(same, same, same)],
            "same",
            compare=True,
            identical=(0, 1),
        )
        train(binary, folder, "cs", setup, objective)
    else:
        items = select(folder, "cs", setup, objective)
        evaluate(
            binary, root / "opportunity-test", "cs", 181890000, 8192, items, workers=4
        )
