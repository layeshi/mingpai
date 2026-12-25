"""Learn when a first chow is worth passing, with per-wall out-of-fold estimates."""

import os

os.environ["VECLIB_MAXIMUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import sys
from pathlib import Path
from time import monotonic

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from paired_adjustment import crossfit
from samples import COLS, ROOT, check, digest, labels, load, np, save
from trees import COUNT, estimate, forest

FIRST = 155460000
HELD = 155574688
SPEC = np.array(
    [
        [0.3, 1.05, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0.3, 1.05, 1.5, 4, -6, -0.6, 0, 1.5, 0, 0, 0, 0],
    ]
)
MARGIN = 0.06


def features(a):
    return np.column_stack([a[:, :512], a[:, [514, 515, 517, 518, 519, 520]]]).astype(
        "d"
    )


def learn(a, first, held, start, count=COUNT):
    x = features(a)
    z, ctrl = labels(a)
    y = z[:, 1] - z[:, 0]
    c = ctrl[:, 1] - ctrl[:, 0]
    fold = (a[:, 512].astype(int) + 155450000 - first) * 5 // (held - first)
    lin, test, model = crossfit(x, y, c, fold, x[:1], y[:1])
    w = np.asarray(model["weights"])
    assert np.allclose(test, x[:1] @ w[:, :-1].T + w[:, -1])
    del model["held_mse"], model["held_mse_zero"]
    pred = np.full_like(y, np.nan)
    for i in range(6):
        train = fold != i
        trees = forest(
            x[train],
            y[train],
            c[train],
            SPEC,
            18305 + i,
            lambda: check(ROOT, start),
            count,
        )
        if i < 5:
            pred[~train] = estimate(x[~train], trees)
        print(
            "fold",
            i,
            "trees",
            len(trees),
            "seconds",
            round(monotonic() - start, 2),
            flush=True,
        )
    assert np.isfinite(pred).all()
    return (lin, pred), {"ridge": model, "trees": trees}


def predict(a, model):
    x = features(a)
    w = np.asarray(model["ridge"]["weights"])
    return x @ w[:, :-1].T + w[:, -1], estimate(x, model["trees"])


def assess(a, forecasts, mode, spec, minimum):
    left, right = [p @ SPEC[spec] for p in forecasts]
    q = [left, right, (left + right) / 2, np.minimum(left, right)][mode]
    chosen = q > MARGIN
    y, _ = labels(a)
    delta = (y[:, 1] - y[:, 0]) * chosen[:, None]
    d = delta.mean(0)
    ok = (
        chosen.sum() >= minimum
        and d[0] > 0
        and d[2] >= -0.0025
        and d[4] <= 0.001
        and d[3] >= 0
    )
    return {
        "mode": mode,
        "spec": spec,
        "positions": len(a),
        "changed": int(chosen.sum()),
        "delta": d.tolist(),
        "se": (delta.std(0, ddof=1) / np.sqrt(len(a))).tolist(),
        "eligible": bool(ok),
    }


def fit(folder):
    start = monotonic()
    check(folder, start)
    assert not (folder / "fit.json").exists()
    a = load(folder)
    cut = np.searchsorted(a[:, 512], HELD - 155450000)
    train, h = a[:cut], a[cut:]
    assert train[-1, 512] < HELD - 155450000 <= h[0, 512]
    p, model = learn(train, FIRST, HELD, start)
    oof = [assess(train, p, i, k, 200) for i in range(4) for k in range(2)]
    pairs = [(v["mode"], v["spec"]) for v in oof if v["eligible"]]
    result = []
    if pairs:
        q = predict(h, model)
        result = [assess(h, q, i, k, 30) for i, k in pairs]
    advance = [[v["mode"], v["spec"]] for v in result if v["eligible"]]
    model["input"] = digest(folder / "samples.json")
    save(folder / "model.json", model)
    check(folder, start)
    save(
        folder / "fit.json",
        {
            "train": oof,
            "held": result,
            "advance": advance,
            "columns": COLS,
            "preferences": SPEC.tolist(),
            "margin": MARGIN,
            "model": digest(folder / "model.json"),
            "first_held": HELD,
            "seconds": monotonic() - start,
        },
    )
    for i, runs in enumerate([oof, result]):
        for v in runs:
            print(
                ["train", "held"][i],
                v["mode"],
                v["spec"],
                v["changed"],
                np.round(v["delta"][:5], 6),
                round(v["se"][0], 6),
            )
    print("advance", advance)


if __name__ == "__main__":
    fit(ROOT / "first-chow")
