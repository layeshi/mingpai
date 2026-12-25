"""Collect three-policy action tables only after confirming interactions."""

import json
from time import monotonic

from samples import BINARY, ROOT, check, collect, digest, load, np, read, save, summary

FIRST = 155270000
COUNT = 65536
HELD = FIRST + COUNT - 8192


def parts(folder):
    a = load(folder)
    cut = np.searchsorted(a[:, 768], HELD - 155260000)
    assert 0 < cut < len(a)
    return a[:cut], a[cut:]


if __name__ == "__main__":
    start = monotonic()
    check(ROOT, start)
    pilot = ROOT / "gpi-check"
    r = json.loads((pilot / "summary.json").read_text())
    assert r["n"] >= 1000 and r["both"] >= 200
    assert digest(BINARY) == json.loads((pilot / "plan.json").read_text())["binary"]
    folder = ROOT / "gpi"
    info = {
        "first": FIRST,
        "count": COUNT,
        "batch": 64,
        "workers": 8,
        "seconds": 3600,
        "binary": digest(BINARY),
    }
    collect(folder, BINARY, info, read)
    a, h = parts(folder)
    result = {
        "train": summary(a),
        "held_positions": len(h),
        "first_held": HELD,
        "seconds": monotonic() - start,
    }
    check(folder, start)
    save(folder / "summary.json", result)
    print(len(a), len(h), result["seconds"])
