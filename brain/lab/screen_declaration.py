"""Test the declaration only after fixing swap and all in-hand decisions."""

import json
import sys
from pathlib import Path

from screen_combined import evaluate
from train_regional import ROOT
from tune_b15 import Sweep

if __name__ == "__main__":
    root = Path("build/b15")
    binary = Path(sys.argv[1])
    base = json.loads(
        (ROOT / "evidence/b15/specialist-test/comparison.json").read_text()
    )["items"][1]
    assert base == [
        4700,
        100,
        70,
        350,
        160,
        4908,
        6,
        6,
        0,
        0,
        0,
        0,
        6,
        0,
        0,
        6,
        0,
        0,
        0,
        0,
        0,
        106,
        100,
        100,
    ]
    items = []
    for code in [100, 4000, 4100, 4300, 4500, 4700, 4900, 5100, 4650, 5050]:
        w = base.copy()
        w[1] = code
        items.append(w)
    probe = Sweep(binary, root / "declaration-parity")
    probe.run(
        "sc", 180969900, 24, items[:2], "unchanged", compare=True, identical=(0, 1)
    )
    evaluate(
        binary,
        root / "declaration-test",
        "sc",
        180970000,
        24576,
        [items[0]] + items[2:],
    )
