"""Check the pilot before generating independent training and held-out decisions."""

import json
from pathlib import Path
from time import monotonic

from samples import ROOT, check, digest, load, np, read, save, summary
from shard_training import collect

FIRST = 155120000
COUNT = 65536
HELD = FIRST + COUNT - 8192


def split(folder):
    a = load(folder)
    cut = np.searchsorted(a[:, 512], HELD - 155110000)
    return a[:cut], a[cut:]


if __name__ == "__main__":
    start = monotonic()
    check(ROOT, start)
    pilot = ROOT / "pair-gate-check"
    r = json.loads((pilot / "summary.json").read_text())
    assert r["all"]["n"] >= 500 and r["all"]["different"] >= 250
    assert all(r["by_base"][k]["n"] >= 100 for k in ["0", "1"])
    binary = Path("build/b15pairgate/pair_gate_collect")
    assert digest(binary) == json.loads((pilot / "plan.json").read_text())["binary"]
    folder = ROOT / "pair-gate"
    info = {
        "first": FIRST,
        "count": COUNT,
        "binary": digest(binary),
        "batch": 64,
        "workers": 2,
        "seconds": 3600,
    }
    collect(folder, binary, info, read)
    a, h = split(folder)
    check(folder, start)
    save(
        folder / "summary.json",
        {"train": summary(a), "held": summary(h), "first_held": HELD},
    )
    print(len(a), len(h), monotonic() - start)
