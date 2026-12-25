"""Separate prospective first deal-in from additional payments in Sichuan."""

import sys
from pathlib import Path

from screen_combined import evaluate
from screen_context import contextual


def guarded(k, hit, first, expense, win, high, kong=0, paid=0, share=100):
    w = contextual(k, share, high=high, win=win, cost=expense)
    w[14] = kong
    w[17:20] = [hit, first, paid]
    return w


if __name__ == "__main__":
    items = [
        contextual(1),
        guarded(1, 90, 45, 5, 15, 12),
        guarded(1, 145, 70, 10, 24, 13, 8),
        guarded(1, 195, 80, 12, 30, 18, 10, 18),
        guarded(1, 130, 115, 0, 22, 24, 6, 25, 80),
        guarded(3, 65, 48, 5, 5, 18, 6),
        guarded(3, 120, 65, 0, 12, 24, 12, 15),
        guarded(5, 100, 50, 8, 25, 10, 6),
        guarded(5, 155, 75, 5, 27, 20, 10, 15),
        guarded(5, 120, 90, 8, 20, 15, 8, 20, 75),
    ]
    evaluate(
        Path(sys.argv[1]), Path("build/b15/liability"), "sc", 180780000, 12288, items
    )
