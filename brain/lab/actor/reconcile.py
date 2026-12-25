"""Audit directly paired development cohorts up to, but excluding, the milestone recheck."""

from extended_parents import (
    MATCHES,
    MORE,
    SEED,
    Path,
    check,
    limit,
    metrics,
    monotonic,
    np,
    read,
    save,
)

LAST = [
    (p + "-test", 1)
    for p in [
        "replicas",
        "high-reward",
        "reward-parts",
        "claim-reward",
        "adaptive",
        "distinct",
    ]
]


def reconcile(root):
    start = monotonic()
    limit(Path("build/b15"), start)
    old = read(root / "parents-paired-13.json")
    parts, stats = check(root, MATCHES + MORE + LAST, expanded=True, split_deals=True)
    assert parts[:13] == old["parts"] and len(parts) == 19
    assert np.array_equal(stats[: old["games_each"] // 4, :, :12].mean(0), old["means"])
    assert stats.shape == (155648, 4, 16)
    assert max(p["first"] + p["count"] for p in parts) < 184299800
    assert np.array_equal(stats[:, :, 12:14].sum(2), stats[:, :, 2])
    assert np.array_equal(stats[:, :, 14:16].sum(2), stats[:, :, 3])
    rng = np.random.default_rng(SEED)
    n = len(stats)
    flat = stats.reshape(n, -1)
    reps = []
    for i in range(100):
        limit(Path("build/b15"), start)
        idx = rng.integers(n, size=(50, n))
        weights = np.stack([np.bincount(q, minlength=n) for q in idx]).astype("d")
        z = (weights @ flat / n).reshape(50, 4, 16)
        if i == 0:
            assert np.array_equal(z[0], stats[idx[0]].mean(0))
        reps.append(metrics(z))
    ci = np.percentile(np.concatenate(reps), [2.5, 97.5], axis=0).T
    mean = stats.mean(0)
    estimates = metrics(mean)
    out = {
        "development_only": True,
        "parts": parts,
        "order": old["order"],
        "games_each": 4 * n,
        "unit": "wall",
        "resamples": 5000,
        "seed": SEED,
        "means": mean.tolist(),
        "columns": old["columns"]
        + ["deal_small", "deal_big", "cost_small", "cost_big"],
        "comparisons": old["comparisons"],
        "relative": estimates[16:].reshape(2, 8).tolist(),
        "relative_intervals": ci[16:].reshape(2, 8, 2).tolist(),
        "delta_762_minus_794": estimates[:16].tolist(),
        "intervals": ci[:16].tolist(),
        "extra_six_means": stats[old["games_each"] // 4 :].mean(0).tolist(),
    }
    limit(Path("build/b15"), start)
    save(root / "parents-paired-19.json", out)
    print(out["games_each"], np.round(out["relative"], 6))
    for i in [0, 1, 2, 3, 4, 12, 13, 14, 15]:
        print(out["columns"][i], round(estimates[i], 7), np.round(ci[i], 7))
    print("big ron 762 minus B14", mean[0, 6] - mean[3, 6])


if __name__ == "__main__":
    reconcile(Path("brain/evidence/b15"))
