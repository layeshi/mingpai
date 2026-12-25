"""Generate new training walls only after the closed-suit counterfactual pilot."""

import json
from time import monotonic

from samples import BINARY, ROOT, check, collect, digest, load, np, read, save, summary

FIRST = 158440000
COUNT = 131072
HELD = FIRST + COUNT - 24576


def parts(folder):
    a = load(folder)
    cut = np.searchsorted(a[:, 512], HELD - 158400000)
    assert 0 < cut < len(a)
    return a[:cut], a[cut:]


if __name__ == "__main__":
    start = monotonic()
    check(ROOT, start)
    pilot = ROOT / "closed-suit-check"
    r = json.loads((pilot / "summary.json").read_text())
    assert (
        r["expand"] == [1]
        and digest(BINARY) == json.loads((pilot / "plan.json").read_text())["binary"]
    )
    folder = ROOT / "closed-suit"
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
        "train": summary(a, HELD - FIRST),
        "held_positions": len(h),
        "first_held": HELD,
        "seconds": monotonic() - start,
    }
    check(folder, start)
    save(folder / "summary.json", result)
    print(len(a), len(h), result["seconds"])
