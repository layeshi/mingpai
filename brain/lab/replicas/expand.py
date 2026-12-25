"""Generate repeated paired outcomes after the separate pilot passes."""

import json
from time import monotonic

from samples import BINARY, ROOT, check, collect, digest, load, np, read, save, summary

FIRST = 155210000
COUNT = 16384
HELD = FIRST + COUNT - 3072


def parts(folder):
    a = load(folder)
    ix = np.searchsorted(a[:, 496], HELD - 155200000)
    assert 0 < ix < len(a)
    return a[:ix], a[ix:]


if __name__ == "__main__":
    start = monotonic()
    check(ROOT, start)
    pilot = ROOT / "replicas-check"
    d = json.loads((pilot / "summary.json").read_text())
    assert d["expand"] and summary(load(pilot))["expand"]
    assert digest(BINARY) == json.loads((pilot / "plan.json").read_text())["binary"]
    folder = ROOT / "replicas"
    info = {
        "first": FIRST,
        "count": COUNT,
        "workers": 8,
        "batch": 64,
        "seconds": 3600,
        "binary": digest(BINARY),
    }
    collect(folder, BINARY, info, read)
    train, held = parts(folder)
    out = {
        "train": summary(train),
        "first_held": HELD,
        "held_positions": len(held),
        "seconds": monotonic() - start,
    }
    check(folder, start)
    save(folder / "summary.json", out)
    print(len(train), len(held), out["seconds"])
