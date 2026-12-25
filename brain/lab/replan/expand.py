"""Generate 762 decision and outcome pairs from fresh training walls."""

import json
from time import monotonic

from samples import (
    BINARY,
    COLS,
    OFFSET,
    ROOT,
    check,
    collect,
    digest,
    labels,
    load,
    np,
    read,
    save,
    valid,
)

FIRST = 159330000
COUNT = 196608
HELD = FIRST + COUNT - 32768
PILOT = ROOT / "replan-check"
FOLDER = ROOT / "replan"


def parts():
    a = load(FOLDER)
    cut = np.searchsorted(a[:, 512], HELD - OFFSET)
    assert 0 < cut < len(a)
    return a[:cut], a[cut:]


def allowed():
    assert digest(BINARY) == json.loads((PILOT / "plan.json").read_text())["binary"]
    return json.loads((PILOT / "summary.json").read_text())["expand"]


def description(a):
    y, _ = labels(a)
    rows = np.arange(len(a))
    chosen = a[:, 519].astype(int)
    result = {
        "positions": len(a),
        "columns": COLS,
        "chosen": np.bincount(chosen, minlength=3).tolist(),
        "actual": y[rows, chosen].sum(0).tolist(),
        "parent_first": y[:, 0].sum(0).tolist(),
        "branches": [],
    }
    for i in [0, 1]:
        selected = valid(a)[:, i]
        d = y[selected, i + 1] - y[selected, 0]
        result["branches"].append(
            {
                "positions": len(d),
                "different": int((d[:, 0] != 0).sum()),
                "delta": d.sum(0).tolist(),
                "se": (d.std(0, ddof=1) / np.sqrt(len(d))).tolist(),
            }
        )
    return result


if __name__ == "__main__":
    start = monotonic()
    check(ROOT, start)
    keep = allowed()
    assert keep
    info = {
        "first": FIRST,
        "count": COUNT,
        "workers": 8,
        "batch": 64,
        "seconds": 3600,
        "binary": digest(BINARY),
        "learn": keep,
        "pilot": digest(PILOT / "summary.json"),
    }
    collect(FOLDER, BINARY, info, read)
    a, h = parts()
    doc = {
        "train": description(a),
        "first_held": HELD,
        "held_positions": len(h),
        "seconds": monotonic() - start,
    }
    check(FOLDER, start)
    save(FOLDER / "summary.json", doc)
    print(len(a), len(h), doc["seconds"])
