"""Check fixed public proposals and the reliability of paired continuation labels."""

import json
import sys
from pathlib import Path
from time import monotonic

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shard_training import check, collect, digest, save

ROOT = Path("build/b15")
BINARY = Path("build/b15pairgate/replicas_collect")
POINTS = np.array([1, 6, 3, 18, -1, -6, -1, -6])
COLS = [
    "plain",
    "net",
    "win",
    "high",
    "deal",
    "cost",
    "big_self",
    "big_ron",
    "immediate",
    "steps",
]


def read(p, first, n):
    a = np.fromfile(p, "f").reshape(-1, 896)
    assert np.isfinite(a).all()
    m = a[:, 496:512]
    assert np.array_equal(m[:, :10], m[:, :10].astype(int))
    wall = m[:, 0].astype(int) + 155200000
    assert ((first <= wall) & (wall < first + n)).all() and (np.diff(wall) > 0).all()
    assert np.array_equal(m[:, 1], wall % 4)
    assert np.isin(m[:, 2], [0, 1]).all() and np.isin(m[:, 3], [0, 1, 2]).all()
    assert (m[:, 4] >= 8).all() and (m[:, 6] >= 2).all()
    x = a[:, :496].reshape(-1, 2, 248)
    assert np.array_equal(x[:, :, 192:200], np.eye(8)[m[:, 8:10].astype(int)])
    assert np.allclose(x[:, :, 200] * 54, m[:, 4:5])
    assert np.allclose(x[:, :, 211] * 15, m[:, 6:7])
    assert (x[:, :, 209] == 0).all() and (m[:, 8:10] <= 3).all()
    assert np.array_equal(x[:, 0, 200:212], x[:, 1, 200:212])
    prob = x[:, :, 224:].reshape(-1, 2, 3, 8).astype("d")
    assert (prob >= 0).all() and (prob.sum(3) <= 1.00001).all()
    q = prob.mean(2)
    win = q[:, :, :4].sum(2)
    high = q[:, :, 1] + q[:, :, 3]
    risk = q[:, :, 4] + q[:, :, 5]
    defense = m[:, 2:3].astype(bool)
    score = (
        q @ POINTS
        + 1.5 * win
        + np.where(defense, 3, 6) * high
        + np.where(defense, 1, 3) * q[:, :, 3]
        - np.where(defense, 9, 4) * risk
        - 0.6 * (risk + 5 * q[:, :, 5])
    )
    assert np.allclose(score, m[:, 10:12], atol=3.0e-6)
    assert np.allclose(high, m[:, 12:14]) and np.allclose(risk, m[:, 14:16])
    assert np.where(
        defense[:, 0],
        risk[:, 1] - risk[:, 0] <= -0.003999,
        (high[:, 1] - high[:, 0] >= 0.004999) | (q[:, 1, 3] - q[:, 0, 3] >= 0.002999),
    ).all()
    z = a[:, 512:].reshape(-1, 16, 2, 12)
    events = z[:, :, :, :8]
    assert np.array_equal(z, z.astype(int))
    assert np.isin(events, [0, 1]).all() and (events.sum(3) <= 1).all()
    assert np.isin(z[:, :, :, 9], [0, 1]).all() and np.all(
        z[:, :, :, 9] <= events[:, :, :, 4:6].sum(3)
    )
    # All immediate reactions to a fixed discard must survive every reshuffle.
    assert (np.ptp(z[:, :, :, 9], axis=1) == 0).all()
    assert (z[:, :, :, 11] >= 0).all() and (z[:, :, :, 11] <= 350).all()
    return a


def load(folder):
    p = json.loads((folder / "plan.json").read_text())
    h = json.loads((folder / "samples.json").read_text())["hashes"]
    pieces = []
    for k in range(p["first"], p["first"] + p["count"], 64):
        f = folder / f"{k}.raw"
        assert digest(f) == h[f.name]
        pieces.append(read(f, k, 64))
    return np.concatenate(pieces)


def labels(a):
    z = a[:, 512:].reshape(-1, 16, 2, 12).astype("d")
    y = z[:, :, :, :8]
    totals = np.stack(
        [
            y @ POINTS,
            z[:, :, :, 8],
            y[:, :, :, :4].sum(3),
            y[:, :, :, 1] + y[:, :, :, 3],
            y[:, :, :, 4] + y[:, :, :, 5],
            y[:, :, :, 4] + 6 * y[:, :, :, 5],
            y[:, :, :, 3],
            y[:, :, :, 1],
            z[:, :, :, 9],
            z[:, :, :, 11],
        ],
        axis=-1,
    )
    return totals[:, :, 1] - totals[:, :, 0]


def stats(delta):
    d = delta.mean(1)
    # Single-draw variance averaged over all 16 exchangeable replicate indices.
    one = delta.var(0, ddof=1).mean(0)
    first = delta[:, :8].mean(1)
    second = delta[:, 8:].mean(1)
    corr = np.mean((first - first.mean(0)) * (second - second.mean(0)), axis=0) / (
        first.std(0) * second.std(0)
    ).clip(1.0e-12)
    return {
        "n": len(d),
        "delta": d.mean(0).tolist(),
        "se": (d.std(0, ddof=1) / np.sqrt(len(d))).tolist(),
        "ratio": (d.var(0, ddof=1) / one.clip(1.0e-12)).tolist(),
        "split_correlation": corr.tolist(),
        "original": delta[:, 0].mean(0).tolist(),
    }


def summary(a):
    d = labels(a)
    defense = a[:, 498] == 1
    immediate = np.any(a[:, 512:].reshape(-1, 16, 2, 12)[:, :, :, 9] > 0, axis=(1, 2))
    groups = {
        "all": np.ones(len(a), bool),
        "attack": ~defense,
        "defense": defense,
        "neither_immediate": ~immediate,
        "attack_no_immediate": ~immediate & ~defense,
        "defense_no_immediate": ~immediate & defense,
    }
    out = {k: stats(d[v]) for k, v in groups.items() if v.sum() >= 2}
    r = out["all"]
    out["expand"] = bool(
        r["n"] >= 500
        and min(out.get(k, {}).get("n", 0) for k in ("attack", "defense")) >= 150
        and r["ratio"][0] < 1 / 3
        and r["split_correlation"][0] > 0
    )
    out["columns"] = COLS
    return out


if __name__ == "__main__":
    start = monotonic()
    check(ROOT, start)
    b = ROOT / "replicas-bin"
    assert digest(b / "probe1.raw") == digest(b / "probe2.raw")
    print("probe", len(read(b / "probe1.raw", 155200000, 128)))
    folder = ROOT / "replicas-check"
    info = {
        "first": 155201000,
        "count": 2048,
        "workers": 6,
        "batch": 64,
        "seconds": 3600,
        "binary": digest(BINARY),
    }
    collect(folder, BINARY, info, read)
    result = summary(load(folder))
    check(folder, start)
    result["seconds"] = monotonic() - start
    save(folder / "summary.json", result)
    for k in ("all", "attack", "defense", "neither_immediate"):
        if k in result:
            r = result[k]
            print(
                k,
                r["n"],
                np.round(r["delta"][:5], 5),
                round(r["ratio"][0], 4),
                round(r["split_correlation"][0], 4),
            )
    print("expand", result["expand"])
