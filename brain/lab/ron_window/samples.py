"""Verify offers and separate reaching a high wait from converting one to a win."""

import json
import sys
from pathlib import Path
from time import monotonic

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shard_training import check, collect, digest, save

ROOT = Path("build/b15")
BINARY = ROOT / "ron-window-bin/collect"
COLS = [
    "wall_offset",
    "seat",
    "strategy",
    "discards",
    "high_waits",
    "types",
    "copies",
    "reached",
    "left_first",
    "missed_entry",
    "narrow_copies",
    "narrow_types",
    "left_wait",
    "other_plays",
    "exposure",
    "offered_copies",
    "offered_types",
    "offers",
    "accept",
    "rob",
    "had_offer",
    "left_offer",
    "draws_high",
    "self_accept",
    "intercepted",
    "net",
    "win",
    "big_ron",
    "big_self",
    "deal",
    "big_deal",
    "cost",
]


def read(path, first, n):
    a = np.fromfile(path, "f").reshape(n, 3, len(COLS))
    assert np.isfinite(a).all() and np.array_equal(a, a.astype(int))
    offset = np.arange(first, first + n) - 157260000
    assert (a[:, :, 0] == offset[:, None]).all() and (
        a[:, :, 1] == offset[:, None] % 4
    ).all()
    assert (a[:, :, 2] == np.arange(3)).all()

    def col(k):
        return a[:, :, COLS.index(k)]

    assert np.array_equal(col("offers") > 0, col("had_offer"))
    assert np.array_equal(col("high_waits") > 0, col("reached"))
    assert np.array_equal(col("accept") - col("intercepted"), col("big_ron"))
    assert np.array_equal(col("self_accept"), col("big_self"))
    assert np.array_equal(col("cost") > 0, col("deal"))
    assert (col("offers") >= col("accept")).all()
    assert (col("win") + col("deal") <= 1).all()
    assert (col("big_ron") + col("big_self") <= col("win")).all()
    assert (col("copies") >= col("types")).all()
    assert (col("offered_copies") >= col("offered_types")).all()
    return a


def describe(a):
    a = a.astype("d")
    d = a[:, 0:1] - a[:, 1:]
    counts = a.sum(0)
    primary = counts[0]
    thresholds = primary[9:11] >= 250
    rates = []
    for row in counts:
        v = dict(zip(COLS, row, strict=True))
        rates.append(
            {
                "reached": v["reached"] / len(a),
                "mean_left_on_entry": v["left_first"] / v["reached"],
                "opportunities_per_entry": v["exposure"] / v["reached"],
                "mean_live_types": v["offered_types"] / v["exposure"],
                "mean_live_copies": v["offered_copies"] / v["exposure"],
                "offers_per_exposure": (v["offers"] - v["rob"]) / v["exposure"],
                "big_ron_per_game": v["big_ron"] / len(a),
            }
        )
    return {
        "columns": COLS,
        "order": ["762", "794", "B14"],
        "walls": len(a),
        "totals": counts.tolist(),
        "rates": rates,
        "deltas": d.mean(0).tolist(),
        "paired_se": (d.std(0, ddof=1) / np.sqrt(len(a))).tolist(),
        "expand_entry": bool(thresholds[0]),
        "expand_width": bool(thresholds[1]),
    }


if __name__ == "__main__":
    start = monotonic()
    check(ROOT, start)
    b = BINARY.parent
    assert digest(b / "probe1.raw") == digest(b / "probe2.raw")
    print("probe", len(read(b / "probe1.raw", 157260000, 128)))
    folder = ROOT / "ron-window"
    info = {
        "first": 157261000,
        "count": 65536,
        "workers": 8,
        "batch": 64,
        "seconds": 3600,
        "binary": digest(BINARY),
    }
    collect(folder, BINARY, info, read)
    hashes = json.loads((folder / "samples.json").read_text())["hashes"]
    pieces = []
    for k in range(info["first"], info["first"] + info["count"], 64):
        p = folder / f"{k}.raw"
        assert digest(p) == hashes[p.name]
        pieces.append(read(p, k, 64))
    report = describe(np.concatenate(pieces))
    report["seconds"] = monotonic() - start
    check(folder, start)
    save(folder / "summary.json", report)
    print(report["expand_entry"], report["expand_width"], report["seconds"])
    print(np.array(report["totals"], int)[:, [7, 9, 10, 14, 17, 18, 24, 27, 28]])
