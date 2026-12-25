"""Fit changes in real 762 continuation values with nested wall cross-validation."""

import os

os.environ["VECLIB_MAXIMUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

from time import monotonic

from expand import FIRST, FOLDER, HELD, allowed, parts
from paired_adjustment import crossfit
from samples import COLS, OFFSET, check, digest, labels, np, save, valid

WEIGHTS = np.zeros((2, len(COLS)))
WEIGHTS[:, [1, 2, 3, 4, 7, 8, 9, 10]] = [
    1.0,
    1.68,
    2.74,
    -4.58,
    1.07,
    -0.03,
    -0.38,
    -2.28,
]
WEIGHTS[1, [6, 9, 10]] += [2, -1, -4]
MIX = (0.25, 0.50, 1.0)


def fit(x, d, c, fold):
    _, probe, m = crossfit(x, d, c, fold, x[:1], d[:1])
    del m["held_mse"], m["held_mse_zero"]
    w = np.asarray(m["weights"])
    assert np.allclose(x[:1] @ w[:, :-1].T + w[:, -1], probe)
    # Exactly the original paths representation, with entry 224 as intercept.
    assert (x[:, 224] == 1).all()
    w[:, 224] += w[:, -1]
    m["weights"] = w[:, :-1].tolist()
    return m


def inputs(a, i):
    x = a[:, 256 * i : 256 * (i + 1)].astype("d")
    x[:, 224] = 1
    return x


def predict(x, m):
    return x @ np.asarray(m["weights"]).T


def train(a, first, held, keep, start):
    y, c = labels(a)
    wall = a[:, 512].astype(int) + OFFSET
    assert wall.min() >= first and wall.max() < held and (np.diff(wall) > 0).all()
    fold = (wall - first) * 5 // (held - first)
    mask = valid(a)
    out = np.zeros((len(a), 2, len(COLS)))
    models = []
    for i in range(2):
        if i not in keep:
            models.append(None)
            continue
        sel = mask[:, i]
        x = inputs(a[sel], i)
        d = y[sel, i + 1] - y[sel, 0]
        u = c[sel, i + 1] - c[sel, 0]
        f = fold[sel]
        for k in range(5):
            check(FOLDER, start)
            use = f != k
            inner = np.arange(use.sum()) * 5 // use.sum()
            m = fit(x[use], d[use], u[use], inner)
            out[sel & (fold == k), i] = predict(x[~use], m)
        models.append(fit(x, d, u, f))
    assert np.isfinite(out).all()
    return models, out


def select(a, p, keep, spec, mix, guard):
    mask = valid(a)
    x = a[:, :512].reshape(-1, 2, 256)
    old = a[:, 520:522].astype("d")
    hit = x[:, :, 88] - x[:, :, 16]
    big = x[:, :, 89] - x[:, :, 17]
    revised = p @ WEIGHTS[spec] + 0.01 * (6 * hit - 117 * big - np.array([-4, 10]))
    gains = old.copy()
    gains[:, keep] += mix * (revised[:, keep] - old[:, keep])
    gains[~mask | (hit > np.float32(0.012))] = 0
    choice = np.column_stack([np.zeros(len(a)), gains]).argmax(1)
    if guard:
        row = np.arange(len(a))
        original = a[:, 519].astype(int)
        parent = x[row, mask.argmax(1), 17]
        risk = np.column_stack([parent, x[:, :, 89]])
        bad = risk[row, choice] > risk[row, original]
        choice[bad] = original[bad]
    return choice


def assess(a, y, p, keep, cfg, minimum):
    original = a[:, 519].astype(int)
    choice = select(a, p, keep, *cfg)
    row = np.arange(len(a))
    ops = a[:, 516:519]
    changed = ops[row, choice] != ops[row, original]
    d = y[row, choice] - y[row, original]
    assert not d[~changed].any()
    v = d.mean(0)
    ok = (
        changed.sum() >= minimum
        and min(v[0], v[1]) > 0
        and v[2] >= -0.001
        and v[3] >= 0
        and v[4] <= 0.0005
        and v[5] <= 0
        and (v[6] > 0 or v[9] < 0)
    )
    return {
        "config": list(cfg),
        "n": len(a),
        "changed": int(changed.sum()),
        "eligible": bool(ok),
        "totals": d.sum(0).tolist(),
        "delta": v.tolist(),
        "se": (d.std(0, ddof=1) / np.sqrt(len(a))).tolist(),
    }


def run(a, h, first, held, keep, start):
    assert h[0, 512] + OFFSET >= held
    models, p = train(a, first, held, keep, start)
    y, _ = labels(a)
    assert np.array_equal(select(a, p, keep, 0, 0, False), a[:, 519])
    train_rows = [
        assess(a, y, p, keep, (spec, mix, g), 250)
        for spec in (0, 1)
        for mix in MIX
        for g in (0, 1)
    ]
    choices = [r["config"] for r in train_rows if r["eligible"]]
    held_rows = []
    if choices:
        yh, _ = labels(h)
        ph = np.zeros((len(h), 2, len(COLS)))
        for i in keep:
            mask = valid(h)[:, i]
            ph[mask, i] = predict(inputs(h[mask], i), models[i])
        held_rows = [assess(h, yh, ph, keep, cfg, 50) for cfg in choices]
    return models, {
        "columns": COLS,
        "objectives": WEIGHTS.tolist(),
        "learn": keep,
        "first_held": held,
        "train": train_rows,
        "held": held_rows,
        "advance": [r["config"] for r in held_rows if r["eligible"]],
    }


if __name__ == "__main__":
    start = monotonic()
    check(FOLDER, start)
    assert not (FOLDER / "fit.json").exists()
    model, doc = run(*parts(), FIRST, HELD, allowed(), start)
    save(
        FOLDER / "model.json",
        {"models": model, "source": digest(FOLDER / "samples.json")},
    )
    check(FOLDER, start)
    doc.update({"seconds": monotonic() - start, "model": digest(FOLDER / "model.json")})
    save(FOLDER / "fit.json", doc)
    for tag in ["train", "held"]:
        for r in doc[tag]:
            print(tag, r["config"], r["changed"], np.asarray(r["totals"], int))
    print("advance", doc["advance"])
