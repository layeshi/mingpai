"""Verify training-only shards before accepting them, retaining any interrupted files."""

import json
from time import monotonic

from samples import FIRST, HELD, ROOT, check, describe, digest, load, np, read, save
from shard_training import collect


def run():
    folder = ROOT / "bellman"
    started = monotonic()
    check(folder, started)
    binary = ROOT / "bellman-bin/collect"
    source = ROOT / "bellman-check"
    pilot = json.loads((source / "summary.json").read_text())
    assert pilot["average"] < pilot["zero"]
    info = json.loads((ROOT / "bellman-incomplete/plan.json").read_text())
    assert (
        info["binary"]
        == digest(binary)
        == json.loads((source / "plan.json").read_text())["binary"]
    )
    assert (
        info["first"],
        info["count"],
        info["batch"],
        info["workers"],
        info["seconds"],
    ) == (FIRST, 65536, 64, 8, 3600)
    collect(folder, binary, info, read)
    start = started
    a = load(folder)
    cut = np.searchsorted(a[:, 224], HELD - 154650000)
    report = {
        "train": describe(a[:cut]),
        "held": describe(a[cut:]),
        "first_held": HELD,
        "seconds": monotonic() - start,
    }
    check(folder, start)
    save(folder / "summary.json", report)
    print(report)


if __name__ == "__main__":
    run()
