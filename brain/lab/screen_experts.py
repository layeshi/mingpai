"""Test Changsha decision mixtures and their unmodified roll-in policy."""

import sys
from pathlib import Path
from screen_combined import evaluate
from screen_fast import policy
from tune_b15 import Sweep


def mix(k, share=100, win=55, high=180, risk=220, cost=15):
    w = policy(430 + k)
    w[1:6] = [share, win, high, risk, cost]
    return w


if __name__ == "__main__":
    root = Path("build/b15")
    binary = Path(sys.argv[1])
    old = policy(412)
    old[1] = 100
    verify = Sweep(binary, root / "cs-expert-parity")
    verify.run(
        "cs", 181289900, 24, [old, mix(1, 0)], "parity", compare=True, identical=(0, 1)
    )
    items = [
        mix(1, 0),
        mix(1),
        mix(2),
        mix(3),
        mix(2, 50, 80, 260, 260),
        mix(1, 70, 60, 300, 225),
        mix(2, 80, 50, 350, 150),
        mix(3, 85, 90, 260, 300),
    ]
    evaluate(binary, root / "cs-expert-test", "cs", 181290000, 4096, items)
