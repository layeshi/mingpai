"""Replicate two exchange corrections with the same post-exchange policy."""

import json
import sys
from pathlib import Path

from screen_combined import evaluate
from train_regional import ROOT

if __name__ == "__main__":
    rows = json.loads(
        (ROOT / "evidence/b15/opening-choice-test/comparison.json").read_text()
    )["items"]
    items = [rows[i] for i in [0, 5, 4]]
    for hit, late, high, win in [(20, 35, 7, 5), (42, 40, 12, 9), (75, 50, 18, 14)]:
        w = rows[5].copy()
        w[8], w[9], w[17], w[20] = win, high, hit, late
        items.append(w)
    evaluate(
        Path(sys.argv[1]), Path("build/b15/reopen-test"), "sc", 180840000, 24576, items
    )
