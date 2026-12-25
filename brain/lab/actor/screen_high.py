"""Measure the cost of raising the high-hand reward on frozen all-action predictions."""

import json
import sys
from pathlib import Path

from screen_transition import Sweep, arm, evaluate, parent
from train_regional import digest, save


def choices():
    return [arm(0), arm()] + [
        arm(high=h, win=w, loss=l)
        for h in (700, 1400, 2800, 5600)
        for w, l in ((100, 400), (300, 900), (600, 1800))
    ]


def select(folder):
    m = json.loads((folder / "milestones.json").read_text())
    r = json.loads((folder / "recheck.json").read_text())["arms"]
    b = r[0]["totals"]
    result = []
    for i, q in enumerate(m["arms"]):
        a = r[i]["totals"]
        assert q["index"] == i and r[i]["weights"] == choices()[i]
        if q["formal_measured"]:
            raise ValueError("prioritize original gate review")
        n = r[i]["games"]
        if i >= 2 and (
            q["near"]
            or (
                a["net"] > b["net"]
                and a["high"] > b["high"]
                and a["win"] >= n * 0.35
                and a["deal_in"] <= n * 0.105
            )
        ):
            result.append(i)
    return sorted(result, key=lambda i: -r[i]["totals"]["net"])[:2]


if __name__ == "__main__":
    root = Path("build/b15")
    binary = Path(sys.argv[1])
    items = choices()
    if len(sys.argv) == 2:
        Sweep(binary, root / "high-reward-parity", workers=4).run(
            "cs",
            184099800,
            24,
            [parent(), items[0]],
            "same",
            compare=True,
            identical=(0, 1),
        )
        evaluate(
            binary, root / "high-reward-test", "cs", 184100000, 8192, items, workers=8
        )
    else:
        folder = Path("brain/evidence/b15/high-reward-test")
        meta = json.loads((folder / "comparison.json").read_text())
        assert digest(binary) == meta["binary"] and meta["items"] == items
        idx = select(folder)
        if sys.argv[2:] == ["--eligible"]:
            save(folder / "selected.json", {"indices": idx})
            print(int(bool(idx)))
        else:
            assert sys.argv[2:] == ["--large"] and idx
            evaluate(
                binary,
                root / "high-reward-large",
                "cs",
                184120000,
                16384,
                [items[j] for j in [0, 1] + idx],
                workers=8,
            )
