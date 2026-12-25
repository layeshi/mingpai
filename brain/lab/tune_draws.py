"""Search full-game Changsha outcomes with explicit self-draw preferences."""

import sys
from pathlib import Path

import numpy as np
from screen_combined import evaluate
from screen_experts import mix
from tune_blend import select, train


def setup(rule):
    assert rule == "cs"
    anchor = mix(1)
    base = mix(1, 100, 75, 210, 290, 24)
    base[6:9] = [40, 125, 28]
    width = [0] * 24
    width[2:9] = [48, 102, 112, 35, 95, 285, 75]
    return anchor, base, width, 181570000, 1536, 8, 1524


def utility(rule, rows, without):
    n, w, d, c, h = rows[:, :5].T
    value = 0.30 * n + 1.05 * without + 1.15 * w - 3.5 * d - 0.15 * c + 1.95 * h
    value -= 2.4 * np.maximum(0, w[0] + 0.003 - w)
    value -= 3.2 * np.maximum(0, d - d[0] + 0.0055)
    value -= 3.7 * np.maximum(0, h[0] + 0.0015 - h)
    return value


if __name__ == "__main__":
    binary = Path(sys.argv[1])
    root = Path("build/b15")
    out = root / "tune-draws"
    if len(sys.argv) == 2:
        train(binary, out, "cs", setup, utility)
    else:
        items = select(out, "cs", setup, utility)
        evaluate(binary, root / "draws-test", "cs", 181720000, 8192, items, workers=4)
