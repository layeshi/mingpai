"""Factor the high reward into three decision types under a fixed opening."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "actor"))
from screen_transition import Sweep, arm, evaluate, parent
from train_regional import digest, save


def choices():
    return [[6, k] + [0] * 21 + [815] for k in range(11)]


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
        if i >= 3 and (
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
        for i, (name, origin) in enumerate(
            [("parity", parent()), ("prior", arm()), ("push", arm(high=1400))]
        ):
            Sweep(binary, root / ("reward-parts-" + name), workers=4).run(
                "cs",
                184139600 + i * 100,
                24,
                [origin, items[i]],
                "same",
                compare=True,
                identical=(0, 1),
            )
        evaluate(
            binary, root / "reward-parts-test", "cs", 184140000, 8192, items, workers=8
        )
    else:
        folder = Path("brain/evidence/b15/reward-parts-test")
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
                root / "reward-parts-large",
                "cs",
                184160000,
                16384,
                [items[j] for j in [0, 1, 2] + idx],
                workers=8,
            )
