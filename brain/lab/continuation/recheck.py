"""Check the small gain in the risk-limited repeat-retention policy."""

import json
import sys
from pathlib import Path

from screen import arm, evaluate
from train_regional import digest

if __name__ == "__main__":
    exe = Path(sys.argv[1])
    m = json.loads(
        Path("brain/evidence/b15/retention-complete-test/comparison.json").read_text()
    )
    assert m["binary"] == digest(exe)
    items = [m["items"][i] for i in (0, 5, 3)]
    assert items == [arm(0), arm(2, high=450, loss=600, risk=10), arm(3)]
    evaluate(
        exe,
        Path("build/b15/retention-repeat"),
        "cs",
        183810000,
        16384,
        items,
        workers=6,
    )
