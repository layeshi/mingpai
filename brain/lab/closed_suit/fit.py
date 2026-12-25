"""Learn the value of retaining a suit without changing 762's decisions elsewhere."""

import os

os.environ["VECLIB_MAXIMUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

from time import monotonic

from expand import FIRST, HELD, parts
from paired_adjustment import crossfit
from samples import COLS, ROOT, check, digest, labels, np, save

PREF = np.zeros((2, len(COLS)))
PREF[:, [0, 1, 17, 6, 7, 4, 5, 15]] = [
    [0.30, 1.05, 1, 3, 4, -4, -0.5, -6],
    [0.30, 1.05, 3, 6, 7, -6, -0.6, -10],
]
MARGIN = 0.06
PRIOR = 350


def features(a):
    old = a[:, :256].astype("d")
    new = a[:, 256:512].astype("d")
    diff = new - old
    forecasts = diff[:, 224:248].reshape(-1, 3, 8).mean(1)
    improve = a[:, 521] > a[:, 520]
    rich = a[:, 517] >= 4
    single = a[:, 523] == 1
    cat = np.minimum(a[:, 516].astype(int) - 6, 2)
    for b in [rich, single, diff[:, 72] > 0, improve]:
        cat = 2 * cat + b
    assert np.all((0 <= cat) & (cat < 48))
    x = np.column_stack(
        [
            old[:, :96],
            old[:, 192:],
            diff[:, :96],
            diff[:, 192:],
            a[:, [516, 517, 520, 521, 523]],
            improve,
            rich,
            single,
            forecasts,
            forecasts * improve[:, None],
            forecasts * rich[:, None],
            forecasts * old[:, 200, None],
            forecasts * (a[:, 516:517] >= 8),
        ]
    )
    assert x.shape == (len(a), 368) and np.isfinite(x).all()
    return x, cat, diff[:, 73] <= 0


def targets(a):
    y, c = labels(a)
    return y[:, 1] - y[:, 0], c[:, 1] - c[:, 0]


def fit(x, cat, d, c, fold):
    _, _, model = crossfit(x, d, c, fold, x[:1], d[:1])
    del model["held_mse"], model["held_mse_zero"]
    z = d + c @ np.asarray(model["controls"])
    means = np.stack([z[cat % 2 == i].mean(0) for i in range(2)])
    table = means[np.arange(48) % 2] * PRIOR
    np.add.at(table, cat, z)
    table /= np.bincount(cat, minlength=48)[:, None] + PRIOR
    assert np.isfinite(table).all()
    model["table"] = table.tolist()
    return model


def predict(x, cat, model):
    w = np.asarray(model["weights"])
    a = x @ w[:, :-1].T + w[:, -1]
    b = np.asarray(model["table"])[cat]
    return np.stack([a, b, (a + b) * 0.5], axis=1)


def assess(d, p, guard, config, minimum):
    method, spec, protect = config
    use = p[:, method] @ PREF[spec] > MARGIN
    if protect:
        use &= guard
    delta = d * use[:, None]
    v = delta.mean(0)
    eligible = (
        use.sum() >= minimum
        and v[0] > 0
        and v[3] > 0
        and v[6] > 0
        and v[2] >= -0.001
        and v[4] <= 0.0005
        and v[15] <= 0
        and v[5] <= 0
    )
    return {
        "config": list(config),
        "changed": int(use.sum()),
        "n": len(d),
        "eligible": bool(eligible),
        "totals": delta.sum(0).tolist(),
        "delta": v.tolist(),
        "se": (delta.std(0, ddof=1) / np.sqrt(len(d))).tolist(),
    }


def run(a, h, first, held, start):
    x, cat, guard = features(a)
    d, c = targets(a)
    wall = a[:, 512].astype(int) + 158400000
    fold = (wall - first) * 5 // (held - first)
    assert (
        (np.diff(wall) > 0).all()
        and wall.min() >= first
        and wall.max() < held
        and h[0, 512] + 158400000 >= held
    )
    pred = np.full((len(a), 3, len(COLS)), np.nan)
    for i in range(5):
        check(ROOT, start)
        train = fold != i
        inner = np.arange(train.sum()) * 5 // train.sum()
        model = fit(x[train], cat[train], d[train], c[train], inner)
        pred[~train] = predict(x[~train], cat[~train], model)
    assert np.isfinite(pred).all()
    oof = [
        assess(d, pred, guard, (i, j, k), 250)
        for i in range(3)
        for j in range(2)
        for k in range(2)
    ]
    choices = [r["config"] for r in oof if r["eligible"]]
    check(ROOT, start)
    model = fit(x, cat, d, c, fold)
    records = []
    if choices:
        hx, hcat, hguard = features(h)
        ph = predict(hx, hcat, model)
        hd, _ = targets(h)
        records = [assess(hd, ph, hguard, cfg, 50) for cfg in choices]
    return model, {
        "train": oof,
        "held": records,
        "advance": [r["config"] for r in records if r["eligible"]],
        "columns": COLS,
        "first_held": held,
        "preferences": PREF.tolist(),
        "margin": MARGIN,
        "prior": PRIOR,
    }


if __name__ == "__main__":
    folder = ROOT / "closed-suit"
    start = monotonic()
    check(folder, start)
    assert not (folder / "fit.json").exists()
    model, doc = run(*parts(folder), FIRST, HELD, start)
    save(
        folder / "model.json",
        {"model": model, "source": digest(folder / "samples.json")},
    )
    check(folder, start)
    doc.update({"model": digest(folder / "model.json"), "seconds": monotonic() - start})
    save(folder / "fit.json", doc)
    for tag in ["train", "held"]:
        for r in doc[tag]:
            print(tag, r["config"], r["changed"], np.array(r["totals"], int))
    print("advance", doc["advance"])
