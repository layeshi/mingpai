"""Assess whether actual waits after a draw, pong or chow merit changing the move."""

import sys
from pathlib import Path

from screen_combined import evaluate
from screen_experts import mix
from tune_b15 import Sweep


def arm(k, share=100, high=0, risk=0, wide=False):
    w = [0] * 24
    w[0:6] = [6, share, 0, high, risk, 0]
    w[18:20] = [4, int(wide)]
    w[23] = 511 + k
    return w


if __name__ == "__main__":
    root = Path("build/b15")
    binary = Path(sys.argv[1])
    base = arm(0, 0)
    probe = Sweep(binary, root / "waits-parity")
    probe.run(
        "cs", 181489900, 24, [mix(1), base], "unchanged", compare=True, identical=(0, 1)
    )
    items = [
        base,
        *[arm(k) for k in range(6)],
        arm(3, 80, 55, 90),
        arm(1, 80, 60, 105, True),
        arm(5, 75, 25, 55, True),
    ]
    evaluate(binary, root / "waits-test", "cs", 181490000, 4096, items)
