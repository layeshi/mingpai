"""Test the recovery of high-value Changsha hands at different opportunity levels."""

import json
import sys
from pathlib import Path

from screen_combined import evaluate
from train_regional import ROOT


def adjust(base, low, middle, strong, risk, draw, early=0):
    w = base.copy()
    w[2] += early
    for pos, increase in [(3, low), (10, middle), (17, strong)]:
        w[pos] += increase
        w[pos + 1] += risk
        w[pos + 4] += draw
    return w


if __name__ == "__main__":
    prior = json.loads(
        (ROOT / "evidence/b15/opportunity-test/comparison.json").read_text()
    )["items"]
    base = prior[3]
    assert base[23] == 541
    items = [prior[0], base]
    for params in [
        (210, 0, 0, 45, 0),
        (0, 145, 0, 55, 0),
        (0, 0, 170, 40, 0),
        (180, 165, 75, 85, 40),
        (245, 145, 75, 110, 85, -30),
        (90, 60, 65, 60, 245),
        (165, 150, 95, 95, -50, -35),
        (180, 130, 85, 130, 120, 5),
    ]:
        items.append(adjust(base, *params))
    evaluate(
        Path(sys.argv[1]),
        Path("build/b15/restore-test"),
        "cs",
        181910000,
        6144,
        items,
        workers=4,
    )
