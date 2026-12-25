"""Evaluate the public-combination risk signal separately for each rule."""

import json
import sys
from pathlib import Path

from screen_combined import evaluate
from screen_experts import mix
from train_regional import ROOT

if __name__ == "__main__":
    rule = sys.argv[2]
    assert rule in ["sc", "cs"]
    if rule == "sc":
        first, count = 180900000, 16384
        base = json.loads((ROOT / "evidence/b15/reopen-4.json").read_text())["weights"]
        assert base[:6] == [4700, 100, 70, 350, 160, 4908]
    else:
        first, count = 181510000, 4096
        base = mix(1)
    items = [base]
    for k in range(1, 10):
        w = base.copy()
        if rule == "sc":
            w[21] = 100 + k
        else:
            w[17] = 520 + k
        items.append(w)
    evaluate(
        Path(sys.argv[1]),
        Path("build/b15/completions-test-" + rule),
        rule,
        first,
        count,
        items,
    )
