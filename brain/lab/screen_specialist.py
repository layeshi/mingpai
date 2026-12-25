"""Evaluate separate action priorities together with exposure controls."""

import json
import sys
from pathlib import Path

from screen_combined import evaluate
from screen_decisions import change
from train_regional import ROOT


def candidate(base, play, pong, win, share, hit, loss, late, high, gang, speed):
    w = change(base, play, pong, win, 6, share, hit, late)
    w[8], w[9], w[14], w[18] = speed, high, gang, loss
    return w


if __name__ == "__main__":
    rows = json.loads(
        (ROOT / "evidence/b15/decisions-test/comparison.json").read_text()
    )["items"]
    base = rows[0]
    items = [base, rows[6]]
    for params in [
        (6, 6, 6, 100, 60, 15, 23, 8, 4, 7),
        (6, 6, 6, 100, 90, 28, 38, 12, 8, 11),
        (6, 6, 6, 100, 115, 42, 56, 18, 9, 14),
        (6, 4, 3, 100, 62, 17, 30, 9, 6, 7),
        (4, 6, 5, 100, 45, 12, 24, 6, 5, 3),
        (2, 4, 6, 100, 86, 25, 34, 8, 6, 4),
        (4, 4, 6, 92, 48, 8, 20, 5, 6, 0),
        (6, 6, 6, 85, 70, 20, 24, 9, 6, 7),
        (4, 6, 4, 110, 50, 16, 20, 6, 4, 4),
    ]:
        items.append(candidate(base, *params))
    evaluate(
        Path(sys.argv[1]),
        Path("build/b15/specialist-test"),
        "sc",
        180940000,
        24576,
        items,
    )
