"""Compare all 16 assignments of the two fixed policies across four action families."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "actor"))
from screen_transition import Sweep, arm, evaluate, parent
from train_regional import digest, save


def selector(k):
    return [6, k] + [0] * 21 + [812]


def choose(folder, exe):
    doc = json.loads((folder / "comparison.json").read_text())
    assert doc["items"] == [selector(i) for i in range(16)] and doc["binary"] == digest(
        exe
    )
    records = json.loads((folder / "recheck.json").read_text())["arms"]
    flags = json.loads((folder / "milestones.json").read_text())["arms"]
    totals = [r["totals"] for r in records]
    p = totals[0]
    best = max(p["net"], totals[15]["net"])
    qualify = []
    for k in range(1, 15):
        t = totals[k]
        if (
            t["net"] > best
            or flags[k]["near"]
            or (
                t["win"] >= p["win"]
                and t["high"] >= p["high"]
                and t["deal_in"] < p["deal_in"]
                and t["cost"] < p["cost"]
            )
        ):
            qualify.append(k)
    keep = [0, 15]
    if qualify:

        def net(k):
            return totals[k]["net"]

        def balance(k):
            t = totals[k]
            n = records[k]["games"]
            return min(
                (net(k) / n - 1.3292) / 0.01,
                (records[k]["relative_gain"] - 0.15) / 0.015,
                (t["win"] / n - 0.35) / 0.002,
                (0.105 - t["deal_in"] / n) / 0.002,
                (t["high"] / n - 0.10) / 0.002,
            ), net(k)

        keep.extend(dict.fromkeys([max(qualify, key=net), max(qualify, key=balance)]))
    return keep


if __name__ == "__main__":
    binary = Path(sys.argv[1])
    root = Path("build/b15")
    evidence = Path("brain/evidence/b15")
    if len(sys.argv) == 2:
        for i, (label, k, original) in enumerate(
            [("parity", 0, parent()), ("prior", 15, arm())]
        ):
            Sweep(binary, root / ("families-" + label), workers=4).run(
                "cs",
                183969800 + i * 100,
                24,
                [original, selector(k)],
                "same",
                compare=True,
                identical=(0, 1),
            )
        evaluate(
            binary,
            root / "families-test",
            "cs",
            183970000,
            8192,
            [selector(k) for k in range(16)],
            workers=6,
        )
    else:
        group = choose(evidence / "families-test", binary)
        if sys.argv[2:] == ["--eligible"]:
            save(
                evidence / "families-test/selected.json",
                {"masks": group, "binary": digest(binary)},
            )
            print(int(len(group) > 2))
        else:
            assert sys.argv[2:] == ["--large"] and len(group) > 2
            print("original settings", group, flush=True)
            evaluate(
                binary,
                root / "families-large",
                "cs",
                184000000,
                16384,
                [selector(k) for k in group],
                workers=6,
            )
