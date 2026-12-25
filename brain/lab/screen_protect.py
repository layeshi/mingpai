"""Apply hand-level risk and check-payment incentives after the revised swap."""

import json
import sys
from pathlib import Path

from screen_combined import evaluate
from train_regional import ROOT

if __name__ == "__main__":
    base = json.loads((ROOT / "evidence/b15/reopen-4.json").read_text())["weights"]
    assert base[:6] == [4700, 100, 70, 350, 160, 4908]
    items = [base]
    for win, high, kong, hit, loss, late in [
        (6, 7, 0, 20, 0, 35),
        (10, 14, 0, 42, 0, 40),
        (12, 20, 7, 58, 0, 52),
        (9, 12, 8, 33, 16, 25),
        (14, 14, 4, 20, 34, 40),
        (8, 10, 5, 60, 0, 25),
    ]:
        w = base.copy()
        w[8], w[9], w[14], w[17], w[18], w[20] = win, high, kong, hit, loss, late
        items.append(w)
    evaluate(
        Path(sys.argv[1]), Path("build/b15/protect-test"), "sc", 180870000, 24576, items
    )
