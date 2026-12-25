"""Split Sichuan response decisions without changing the already trained opening."""

import json
import sys
from pathlib import Path

from screen_combined import evaluate
from train_regional import ROOT


def change(base, play, pong, win, paid, share, guard=0, check=0):
    w = base.copy()
    w[6], w[7], w[12], w[15], w[23] = play, pong, win, paid, share
    w[17], w[20] = guard, check
    return w


if __name__ == "__main__":
    items = json.loads(
        (ROOT / "evidence/b15/completions-test-sc/comparison.json").read_text()
    )["items"]
    base = items[6]
    assert base[:6] == [4700, 100, 70, 350, 160, 4908] and base[21:] == [106, 100, 0]
    items = [base]
    for k in range(1, 7):
        items.append(change(base, k, k, k, k, 100))
    items.extend(
        [
            change(base, 0, 0, 5, 5, 100),
            change(base, 0, 2, 3, 5, 85, 32, 30),
            change(base, 3, 4, 4, 5, 80, 40, 35),
            change(base, 0, 6, 2, 6, 80, 48, 35),
            change(base, 0, 0, 0, 5, 100),
        ]
    )
    evaluate(
        Path(sys.argv[1]),
        Path("build/b15/decisions-test"),
        "sc",
        180920000,
        16384,
        items,
    )
