"""Evaluate fixed intermediate policies and their three original controls."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "actor"))
from screen_transition import arm, evaluate, parent
from train_regional import digest, save


def designs(distinct=False):
    if distinct:
        return [parent(), arm()] + [[0] * 23 + [j] for j in (785, 817, 818, 844, 845)]
    return [parent(), arm()] + [[0] * 23 + [j] for j in (785, 817, 818, 819)]


def select(folder, distinct=False):
    start = 5 if distinct else 3
    items = designs(distinct)
    m = json.loads((folder / "milestones.json").read_text())["arms"]
    r = json.loads((folder / "recheck.json").read_text())["arms"]
    n = r[0]["games"]
    b = r[2]["totals"]
    result = []
    for i in range(start, len(items)):
        d = r[i]["totals"]
        assert r[i]["index"] == i == m[i]["index"] and r[i]["weights"] == items[i]
        if m[i]["formal_measured"]:
            raise ValueError("formal gate review required")
        if (
            m[i]["near"]
            or (
                d["net"] >= max(b["net"], r[0]["totals"]["net"]) + n * 0.01
                and d["win"] >= 0.35 * n
                and d["deal_in"] <= 0.105 * n
            )
            or (
                d["net"] >= b["net"]
                and d["high"] >= b["high"] + 0.002 * n
                and d["deal_in"] <= b["deal_in"]
                and d["cost"] <= b["cost"]
            )
        ):
            result.append(i)
    return result


if __name__ == "__main__":
    root = Path("build/b15")
    binary = Path(sys.argv[1])
    distinct = "--distinct" in sys.argv[2:]
    if distinct:
        sys.argv.remove("--distinct")
    tag = "distinct" if distinct else "adaptive"
    first = 184250000 if distinct else 184210000
    controls = 5 if distinct else 3
    items = designs(distinct)
    if len(sys.argv) == 2:
        evaluate(binary, root / (tag + "-test"), "cs", first, 8192, items, workers=8)
    else:
        folder = Path("brain/evidence/b15") / (tag + "-test")
        doc = json.loads((folder / "comparison.json").read_text())
        assert doc["binary"] == digest(binary) and doc["items"] == items
        idx = select(folder, distinct)
        if sys.argv[2:] == ["--eligible"]:
            save(folder / "selected.json", {"indices": idx})
            print(int(bool(idx)))
        else:
            assert sys.argv[2:] == ["--large"] and idx
            evaluate(
                binary,
                root / (tag + "-large"),
                "cs",
                first + 20000,
                16384,
                [items[j] for j in list(range(controls)) + idx],
                workers=8,
            )
