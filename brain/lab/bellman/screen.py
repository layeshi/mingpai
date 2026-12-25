"""Keep the fixed 762 and 794 opponents of interest on both fresh development blocks."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "actor"))
from screen_transition import Sweep, arm, evaluate, parent
from train_regional import digest, save


def designs():
    items = [arm(mode=0), arm()]
    for params in [
        {},
        {"keep": 4},
        {"win": 130, "high": 455, "loss": 535, "cost": 55, "draw": 20, "big": 210},
    ]:
        for version in [809, 810]:
            w = arm(**params)
            w[23] = version
            items.append(w)
    return items


def shortlist(root, binary):
    doc = json.loads((root / "comparison.json").read_text())
    assert doc["items"] == designs() and digest(binary) == doc["binary"]
    m = json.loads((root / "recheck.json").read_text())
    base = m["arms"][1]["totals"]
    options = []
    for item in m["arms"][2:]:
        t = item["totals"]
        if t["net"] > base["net"] or (
            t["high"] > base["high"]
            and t["deal_in"] < base["deal_in"]
            and t["cost"] < base["cost"]
        ):
            options.append(item["index"])
    keep = [0, 1]
    if options:

        def net(j):
            return m["arms"][j]["totals"]["net"]

        def balance(j):
            x = m["arms"][j]
            t = x["totals"]
            n = x["games"]
            return min(
                (t["net"] / n - 1.3292) / 0.01,
                (x["relative_gain"] - 0.15) / 0.015,
                (t["win"] / n - 0.35) / 0.002,
                (0.105 - t["deal_in"] / n) / 0.002,
                (t["high"] / n - 0.10) / 0.002,
            ), net(j)

        keep.extend(dict.fromkeys([max(options, key=net), max(options, key=balance)]))
    return keep


if __name__ == "__main__":
    binary = Path(sys.argv[1])
    root = Path("build/b15")
    items = designs()
    if len(sys.argv) == 2:
        assert json.loads((root / "bellman/fit.json").read_text())["advance"] == [1, 4]
        Sweep(binary, root / "bellman-parity", workers=4).run(
            "cs",
            183889900,
            24,
            [parent(), items[0]],
            "same",
            compare=True,
            identical=(0, 1),
        )
        evaluate(binary, root / "bellman-test", "cs", 183890000, 4096, items, workers=6)
    else:
        assert sys.argv[2:] == ["--large"]
        indices = shortlist(Path("brain/evidence/b15/bellman-test"), binary)
        print("indices", indices, flush=True)
        save(
            root / "bellman-picked.json",
            {"original": indices, "binary": digest(binary)},
        )
        evaluate(
            binary,
            root / "bellman-large",
            "cs",
            183910000,
            16384,
            [items[j] for j in indices],
            workers=6,
        )
