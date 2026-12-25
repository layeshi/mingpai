"""Repeat fixed multi-objective and unconditional utility settings on a larger block."""

import json
import sys
from pathlib import Path

from screen import evaluate, option
from train_regional import digest

if __name__ == "__main__":
    exe = Path(sys.argv[1])
    m = json.loads(
        Path("brain/evidence/b15/suit-choice-test/comparison.json").read_text()
    )
    assert digest(exe) == m["binary"]
    items = [m["items"][j] for j in [0, 2, 8, 1]]
    assert items == [option(), option(1, 1), option(3, 1), option(1)]
    evaluate(
        exe,
        Path("build/b15/suit-choice-repeat"),
        "cs",
        183870000,
        16384,
        items,
        workers=6,
    )
