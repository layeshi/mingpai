"""Learn the paired payoff of taking an offered pung instead of passing."""

import os

os.environ["VECLIB_MAXIMUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
from time import monotonic

from expand import FIRST, HELD, split
from paired_adjustment import crossfit
from samples import COLS, ROOT, check, digest, labels, np, save

PREFERENCES = np.array(
    [
        [0.3, 1.05, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0.3, 1.05, 1.5, 4, -6, -0.6, 0, 1.5, 0, 0, 0, 0],
        [0.3, 1.05, 3, 5, -9, -1, 0, 2, 0, 0, 0, 0],
    ]
)
MARGIN = 0.08


def diff(a):
    y, c = labels(a)
    return y[:, 1] - y[:, 0], c[:, 1] - c[:, 0]


def assess(a, p, spec, minimum):
    original = a[:, 514].astype(int)
    # A tie keeps the original choice. Six pairs stay with 762.
    signed = 1 - 2 * original
    changed = ((p @ PREFERENCES[spec]) * signed > MARGIN) & (a[:, 515] < 6)
    delta = (changed * signed)[:, None] * diff(a)[0]
    d = delta.mean(0)
    assert not np.any(changed & (a[:, 515] == 6))
    return {
        "spec": spec,
        "positions": len(a),
        "changed": int(changed.sum()),
        "to_peng": int((changed & (original == 0)).sum()),
        "to_pass": int((changed & (original == 1)).sum()),
        "delta": d.tolist(),
        "se": (delta.std(0, ddof=1) / np.sqrt(len(a))).tolist(),
        "eligible": bool(d[0] > 0 and d[4] <= 0.002 and changed.sum() >= minimum),
    }


def learn(a, h, index, first, held):
    if index == 1:
        a = a[a[:, 515] == 3]
        h = h[h[:, 515] == 3]
    fold = (a[:, 512].astype(int) + 155110000 - first) * 5 // (held - first)
    x = a[:, :512].astype("d")
    y, c = diff(a)
    # Keep the evaluation labels sealed during hyperparameter selection.
    oof, probe, model = crossfit(x, y, c, fold, x[:1], y[:1])
    del model["held_mse"], model["held_mse_zero"]
    w = np.asarray(model["weights"])
    assert w.shape == (12, 513) and np.allclose(x[:1] @ w[:, :-1].T + w[:, -1], probe)
    train = [assess(a, oof, k, 100) for k in range(len(PREFERENCES))]
    eligible = [v["spec"] for v in train if v["eligible"]]
    result = {"scope": "three" if index else "all", "train": train, "held": []}
    if eligible:
        p = h[:, :512].astype("d") @ w[:, :-1].T + w[:, -1]
        result["held"] = [assess(h, p, k, 25) for k in eligible]
        result["mse"] = np.mean((diff(h)[0] - p) ** 2, axis=0).tolist()
        result["zero_mse"] = np.mean(diff(h)[0] ** 2, axis=0).tolist()
    return model, result


def fit(folder):
    start = monotonic()
    check(folder, start)
    assert not (folder / "fit.json").exists()
    a, h = split(folder)
    assert a[-1, 512] < HELD - 155110000 <= h[0, 512]
    runs = [learn(a, h, j, FIRST, HELD) for j in (0, 1)]
    advance = [
        [j, v["spec"]]
        for j, (_, r) in enumerate(runs)
        for v in r["held"]
        if v["eligible"]
    ]
    check(folder, start)
    save(
        folder / "model.json",
        {"models": [m for m, r in runs], "input": digest(folder / "samples.json")},
    )
    save(
        folder / "fit.json",
        {
            "columns": COLS,
            "preferences": PREFERENCES.tolist(),
            "margin": MARGIN,
            "runs": [r for m, r in runs],
            "advance": advance,
            "seconds": monotonic() - start,
            "model": digest(folder / "model.json"),
        },
    )
    for _, r in runs:
        for part in ("train", "held"):
            for v in r[part]:
                print(
                    r["scope"],
                    part,
                    v["spec"],
                    v["changed"],
                    np.round(v["delta"][:5], 6),
                    round(v["se"][0], 6),
                )
    print("advance", advance)


if __name__ == "__main__":
    fit(ROOT / "pair-gate")
