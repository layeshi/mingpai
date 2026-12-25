"""Update the nine paired batches with two additional test/retest pairs."""

import os

os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
from time import monotonic

from compare_parents import MATCHES, Path, check, np, read, save
from train_balance import check as limit

MORE = [
    ("families-test", 15),
    ("families-large", 1),
    ("compound-test", 1),
    ("compound-large", 1),
]
SEED = 154497


def metrics(means):
    # Shape [..., (762,794,B13,B14), columns].
    x = means[..., :2, :5]
    gain = x[..., 0] / means[..., 3, None, 0] - 1
    defensive = x[..., 2:4] - means[..., 2, None, 2:4]
    compared = np.concatenate([x, gain[..., None], defensive], axis=-1)
    diff = means[..., 0, :] - means[..., 1, :]
    return np.concatenate([diff, compared.reshape(diff.shape[:-1] + (16,))], axis=-1)


def extend(root):
    started = monotonic()
    limit(Path("build/b15"), started)
    previous = read(root / "parents-paired.json")
    parts, stats = check(root, MATCHES + MORE, expanded=True)
    assert parts[: len(MATCHES)] == previous["parts"]
    assert np.array_equal(stats[: previous["games"] // 4].mean(0), previous["means"])
    assert len(stats) == 98304 and stats.shape[1:] == (4, 12)
    assert np.isfinite(stats).all()
    # A bootstrap count per physical wall gives the same result as visiting all
    # four seats for every sampled wall, and uses each index set for all versions.
    rng = np.random.default_rng(SEED)
    out = []
    flat = stats.reshape(len(stats), -1)
    for k in range(100):
        limit(Path("build/b15"), started)
        idx = rng.integers(len(stats), size=(50, len(stats)))
        counts = np.stack([np.bincount(v, minlength=len(stats)) for v in idx]).astype(
            "d"
        )
        m = (counts @ flat / len(stats)).reshape(50, 4, 12)
        if k == 0:
            assert np.array_equal(m[0], stats[idx[0]].mean(0))
        out.append(metrics(m))
    mean = stats.mean(0)
    values = metrics(mean)
    ci = np.percentile(np.concatenate(out), [2.5, 97.5], axis=0).T
    new = stats[previous["games"] // 4 :]
    doc = {
        "development_only": True,
        "games_each": 4 * len(stats),
        "parts": parts,
        "resamples": 5000,
        "seed": SEED,
        "unit": "wall",
        "order": previous["order"],
        "columns": previous["columns"],
        "means": mean.tolist(),
        "last_four_means": new.mean(0).tolist(),
        "delta_762_minus_794": values[:12].tolist(),
        "intervals": ci[:12].tolist(),
        "comparisons": [
            "net",
            "win",
            "deal",
            "cost",
            "high",
            "gain_vs14",
            "deal_vs13",
            "cost_vs13",
        ],
        "relative": values[12:].reshape(2, 8).tolist(),
        "relative_intervals": ci[12:].reshape(2, 8, 2).tolist(),
        "seconds": monotonic() - started,
    }
    limit(Path("build/b15"), started)
    save(root / "parents-paired-13.json", doc)
    print("each", doc["games_each"], "seconds", doc["seconds"])
    print(np.round(mean[:, :5], 6))
    print("delta", np.round(np.column_stack([values[:7], ci[:7]]), 6))
    print("compared", np.round(doc["relative"], 6))
    print("gain CI", np.round(np.array(doc["relative_intervals"])[:, 5], 6))


if __name__ == "__main__":
    extend(Path("brain/evidence/b15"))
