"""Per-wall contributions of mutually exclusive high hands to the 762 vs B14 gap."""

import os

os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
from time import monotonic

from payments import Path, digest, gzip, np, read, save
from train_balance import check


def profile(rows):
    shape = rows[:, 5]
    assert np.isin(shape, [1, 2, 4, 5, 6]).all()
    flush = (shape & 4) != 0
    labels = {
        "all": shape > 0,
        "pung_only": shape == 1,
        "seven_only": shape == 2,
        "flush_only": shape == 4,
        "overlap": flush & (shape != 4),
        "any_flush": flush,
        "flush_first_chow": flush & (rows[:, 7] == 1),
        "flush_first_pung": flush & (rows[:, 7] == 2),
        "flush_other": flush & ~np.isin(rows[:, 7], [1, 2]),
        "pung_pair_finish": (shape == 1) & (rows[:, 9] == 1),
        "pung_triplet_finish": (shape == 1) & (rows[:, 9] == 0),
    }
    return labels


def run(root):
    start = monotonic()
    work = Path("build/b15/high-762")
    check(work, start)
    f = root / "high-762"
    r = read(f / "summary.json")
    src = root / "parents-paired-19.json"
    assert digest(src) == r["source"] and digest(f / "replay.tsv.gz") == r["table"]
    parent = read(src)
    walls = np.sort(
        np.concatenate(
            [np.arange(q["first"], q["first"] + q["count"]) for q in parent["parts"]]
        )
    )
    assert len(walls) == len(np.unique(walls)) == 155648
    with gzip.open(f / "replay.tsv.gz") as stream:
        x = np.loadtxt(stream, dtype=int)
    assert len(x) == r["replayed"]
    arrays = []
    for j, k in [(0, 762), (3, 14)]:
        a = x[x[:, 2] == k]
        assert len(np.unique(4 * a[:, 0] + a[:, 1])) == len(a)
        idx = np.searchsorted(walls, a[:, 0])
        assert np.array_equal(walls[idx], a[:, 0])
        group = profile(a)
        outcomes = []
        for selfdraw in [0, 1]:
            use = a[:, 3] == selfdraw
            data = np.column_stack(
                [
                    np.bincount(idx[use & v], minlength=len(walls))
                    for v in group.values()
                ]
            )
            assert np.array_equal(data[:, 0], data[:, 1:5].sum(1))
            assert np.array_equal(data[:, 5], data[:, 6:9].sum(1))
            assert np.array_equal(data[:, 1], data[:, 9:11].sum(1))
            assert data[:, 0].sum() == round(
                parent["means"][j][6 - selfdraw] * 4 * len(walls)
            )
            outcomes.append(data)
        arrays.append(np.stack(outcomes, axis=1))
    d = (arrays[0] - arrays[1]).astype("d") * 0.25
    rng = np.random.default_rng(157260)
    reps = []
    n = len(walls)
    for _ in range(100):
        check(work, start)
        ix = rng.integers(n, size=(50, n))
        weights = np.stack([np.bincount(row, minlength=n) for row in ix]).astype("d")
        reps.append(weights @ d.reshape(n, -1) / n)
    ci = np.percentile(np.vstack(reps), [2.5, 97.5], axis=0).T.reshape(2, len(group), 2)
    doc = {
        "development_only": True,
        "source": r["table"],
        "games_each": n * 4,
        "order": ["762", "B14"],
        "outcomes": ["ron", "self"],
        "columns": list(group),
        "totals": [v.sum(0).tolist() for v in arrays],
        "delta_per_10000": (10000 * d.mean(0)).tolist(),
        "intervals_per_10000": (10000 * ci).tolist(),
        "seed": 157260,
        "resamples": 5000,
        "unit": "wall",
    }
    save(f / "by-type.json", doc)
    for j, name in enumerate(group):
        print(
            name,
            [int(v[:, 0, j].sum()) for v in arrays],
            np.round(d.mean(0)[:, j] * 10000, 3),
            np.round(ci[0, j] * 10000, 3),
        )


if __name__ == "__main__":
    run(Path("brain/evidence/b15"))
