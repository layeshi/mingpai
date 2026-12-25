"""Test chance controls using the original settlement, holding other weights fixed."""

import sys
from pathlib import Path
from screen_combined import evaluate
from screen_experts import mix


def choice(i, win=55, high=180, risk=220):
    w = mix(1, 100, win, high, risk)
    w[23] = 470 + i
    return w


if __name__ == "__main__":
    items = [
        mix(1),
        *[choice(i) for i in range(1, 7)],
        choice(5, 88, 260, 290),
        choice(4, 86, 240, 280),
    ]
    evaluate(
        Path(sys.argv[1]), Path("build/b15/control-test"), "cs", 181410000, 4096, items
    )
