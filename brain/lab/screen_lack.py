"""Isolate Sichuan suit declarations after a fixed three-tile exchange."""

import json
import sys
from pathlib import Path

from screen_combined import evaluate
from train_regional import ROOT


def candidates():
    base = json.loads((ROOT / "evidence/b15/open-five-pooled.json").read_text())[
        "weights"
    ]
    assert base[:6] == [4700, 100, 70, 350, 160, 4908]
    return [
        [base[0], *four, *base[5:]]
        for four in [
            base[1:5],
            [100, 70, 500, 160],
            [100, 70, 650, 160],
            [100, 70, 900, 160],
            [100, 100, 550, 250],
            [70, 70, 520, 200],
            [115, 70, 500, 220],
            [100, 45, 250, 120],
        ]
    ]


if __name__ == "__main__":
    evaluate(
        Path(sys.argv[1]),
        Path("build/b15/lack-test"),
        "sc",
        182350000,
        24576,
        candidates(),
        workers=4,
    )
