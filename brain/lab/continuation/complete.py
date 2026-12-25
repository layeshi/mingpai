"""Repeat the unmodified 797 screen, checking the original version and parameters."""

import json
import sys
from pathlib import Path

from screen import Sweep, arm, evaluate, parent
from train_regional import digest

if __name__ == "__main__":
    binary = Path(sys.argv[1])
    root = Path("build/b15")
    src = Path(
        "brain/evidence/b15/cs-retain-fresh-incomplete/cs-retain-fresh-test/comparison.json"
    )
    prev = json.loads(src.read_text())
    assert (
        prev["binary"] == digest(binary)
        and prev["rule"] == "cs"
        and prev["count"] == 4096
    )
    items = prev["items"]
    assert len(items) == 8 and all(x[-1] == 797 for x in items) and items[0] == arm(0)
    Sweep(binary, root / "retention-complete-parity", workers=4).run(
        "cs",
        183789900,
        24,
        [parent(), items[0]],
        "same",
        compare=True,
        identical=(0, 1),
    )
    evaluate(
        binary,
        root / "retention-complete-test",
        "cs",
        183790000,
        4096,
        items,
        workers=6,
    )
