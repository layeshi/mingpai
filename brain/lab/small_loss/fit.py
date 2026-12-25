"""Separate the risk of the current discard from later play in paired 762 decisions."""

import os

os.environ["VECLIB_MAXIMUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

from time import monotonic

from expand import FIRST, HELD, parts
from paired_adjustment import crossfit
from samples import COLS, ROOT, check, digest, labels, np, save

EDGES = np.array([0.005, 0.01, 0.02, 0.04, 0.08, 0.16, 0.30])
PREF = np.zeros((2, 16))
PREF[:, [0, 1, 2, 3, 5, 7, 11]] = [0.3, 1.05, 1.5, 4, -0.6, -8, 1.5]
PREF[:, 6] = [-4, -8]
MARGIN = 0.04


def features(a):
    old = a[:, :256].astype("d")
    new = a[:, 256:512].astype("d")
    diff = new - old
    risk = np.maximum(
        0.0, np.column_stack([old[:, 72] - old[:, 73], new[:, 72] - new[:, 73]])
    )
    # The four post-discard forecast differences below distinguish
    # future small and big deal-ins, high ron, and any self draw.
    p = diff[:, 224:248].reshape(-1, 3, 8).mean(1)
    guard = (p[:, 1] >= -0.001) & (p[:, 2] + p[:, 3] >= -0.001)
    shifted = np.column_stack([p[:, 4], p[:, 5], p[:, 1], p[:, 2] + p[:, 3]])
    delayed = shifted[:, 0] - (risk[:, 1] - risk[:, 0])
    x = np.column_stack(
        [
            old[:, :96],
            old[:, 192:],
            diff[:, :96],
            diff[:, 192:],
            risk,
            shifted,
            delayed,
            shifted * old[:, 200, None],
            shifted * (old[:, 80, None] > 0),
            shifted * (old[:, 85, None] > 0),
        ]
    )
    assert x.shape == (len(a), 339) and np.isfinite(x).all()
    return x, risk, guard


def bins(risk):
    return np.searchsorted(EDGES, risk, side="right")


def calibrate(risk, observed):
    # Both alternatives share the same bins. Use 50 predicted observations
    # as prior mass in each bin. No held-out actions enter these totals.
    ids = bins(risk).ravel()
    n = np.bincount(ids, minlength=len(EDGES) + 1)
    seen = np.bincount(ids, weights=observed.ravel(), minlength=len(n))
    forecast = np.bincount(ids, weights=risk.ravel(), minlength=len(n))
    midpoint = np.convolve(np.r_[0.0, EDGES, 1.0], np.array([0.5, 0.5]), mode="valid")
    avg = np.divide(forecast, n, out=midpoint, where=n > 0)
    return (seen + 50 * avg) / (n + 50)


def difference(risk, table):
    v = np.asarray(table)[bins(risk)]
    return v[:, 1] - v[:, 0]


def train(a, branch, first, held):
    x, risk, _ = features(a)
    y, c = labels(a)
    d = y[:, branch] - y[:, 0]
    # The residual still includes zero on truncated branches. Computing
    # later small losses as a difference does not condition on survival.
    d = np.column_stack([d, d[:, 6] - d[:, 8]])
    observed = y[:, [0, branch], 8]
    fold = (a[:, 512].astype(int) + 157100000 - first) * 5 // (held - first)
    p, probe, model = crossfit(x, d, c[:, branch] - c[:, 0], fold, x[:1], d[:1])
    del model["held_mse"], model["held_mse_zero"]
    w = np.asarray(model["weights"])
    assert np.allclose(probe, x[:1] @ w[:, :-1].T + w[:, -1])
    now = np.full(len(a), np.nan)
    for i in range(5):
        use = fold != i
        now[~use] = difference(risk[~use], calibrate(risk[use], observed[use]))
    assert np.isfinite(now).all()
    model.update({"branch": branch, "calibration": calibrate(risk, observed).tolist()})
    return model, p, now


def predict(a, model):
    x, risk, _ = features(a)
    w = np.asarray(model["weights"])
    return x @ w[:, :-1].T + w[:, -1], difference(risk, model["calibration"])


def evaluate(p, now, guard, method, spec, protect):
    q = p[:, :16].copy()
    if method != 0:
        later = p[:, 16]
        weight = 1.0 if method == 1 else 0.5
        q[:, 6] = (1 - weight) * q[:, 6] + weight * (now + later)
    result = q @ PREF[spec] > MARGIN
    if protect:
        result &= guard
    return result


def assess(a, p, now, config, minimum):
    guard = features(a)[2]
    changed = evaluate(p, now, guard, *config)
    y, _ = labels(a)
    d = (y[:, 1] - y[:, 0]) * changed[:, None]
    v = d.mean(0)
    ok = (
        changed.sum() >= minimum
        and v[0] > 0
        and v[6] < 0
        and v[7] <= 0
        and v[5] <= 0
        and v[2] >= -0.001
        and v[3] >= -0.001
    )
    return {
        "config": list(config),
        "n": len(a),
        "changed": int(changed.sum()),
        "eligible": bool(ok),
        "totals": d.sum(0).tolist(),
        "delta": v.tolist(),
        "se": (d.std(0, ddof=1) / np.sqrt(len(a))).tolist(),
    }


def run(a, h, first, held, start):
    models = []
    records = []
    advance = []
    for branch in (1, 2):
        check(ROOT, start)
        m, p, now = train(a, branch, first, held)
        models.append(m)
        oof = [
            assess(a, p, now, (k, j, g), 150)
            for k in range(3)
            for j in range(2)
            for g in range(2)
        ]
        choices = [r["config"] for r in oof if r["eligible"]]
        result = []
        if choices:
            ph, n = predict(h, m)
            result = [assess(h, ph, n, v, 25) for v in choices]
            advance.extend([[branch, *r["config"]] for r in result if r["eligible"]])
        records.append({"branch": branch, "train": oof, "held": result})
    return models, {
        "runs": records,
        "columns": COLS,
        "preferences": PREF.tolist(),
        "margin": MARGIN,
        "advance": advance,
        "edges": EDGES.tolist(),
        "first_held": held,
    }


if __name__ == "__main__":
    folder = ROOT / "small-loss"
    start = monotonic()
    check(folder, start)
    assert not (folder / "fit.json").exists()
    models, doc = run(*parts(folder), FIRST, HELD, start)
    save(
        folder / "model.json",
        {"models": models, "source": digest(folder / "samples.json")},
    )
    check(folder, start)
    doc.update({"model": digest(folder / "model.json"), "seconds": monotonic() - start})
    save(folder / "fit.json", doc)
    for r in doc["runs"]:
        for tag in ("train", "held"):
            for a in r[tag]:
                print(
                    tag,
                    r["branch"],
                    a["config"],
                    a["changed"],
                    np.array(a["totals"][:12], int),
                )
    print("advance", doc["advance"])
