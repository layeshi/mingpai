"""Fit conditions for changing only the response on a high-reward disagreement."""

import os

os.environ["VECLIB_MAXIMUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

from time import monotonic

from expand import FIRST, HELD, parts
from paired_adjustment import crossfit
from samples import COLS, ROOT, check, digest, labels, np, save

SPEC = np.array(
    [
        [0.3, 1.05, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0.3, 1.05, 1.5, 4, -6, -0.6, 0, 1.5, 0, 0, 0, 0],
    ]
)
MARGIN = 0.06


def features(a):
    old = a[:, :256].astype("d")
    new = a[:, 256:512].astype("d")
    d = new - old
    typ = np.select(
        [
            (a[:, 515] == 0) & (a[:, 516] == 2),
            (a[:, 515] == 0) & (a[:, 516] == 3),
            (a[:, 515] == 2) & (a[:, 516] == 0),
            (a[:, 515] == 3) & (a[:, 516] == 0),
        ],
        [0, 1, 2, 3],
        default=4,
    )
    crossing = a[:, 519].astype("d")
    g = typ * 2 + (crossing >= 7)
    x = np.column_stack(
        [
            old[:, :96],
            old[:, 192:],
            d[:, :96],
            d[:, 192:],
            np.eye(10)[g],
            crossing,
            crossing**2,
            a[:, 517],
            a[:, 518],
            d[:, 224:248] * crossing[:, None],
            d[:, 224:248] * old[:, 200, None],
        ]
    )
    assert x.shape[1] == 382 and np.isfinite(x).all()
    return x, g


def lookup(y, g):
    # 128 pseudo-observations at the category average. Sparse categories
    # additionally borrow 64 observations at the overall response average.
    out = []
    for k in range(10):
        family = (g // 2) == (k // 2)
        center = (y[family].sum(0) + 64 * y.mean(0)) / (family.sum() + 64)
        sub = g == k
        out.append((y[sub].sum(0) + 128 * center) / (sub.sum() + 128))
    return np.asarray(out)


def train(a, branch, first, held):
    x, g = features(a)
    y, c = labels(a)
    label = y[:, branch] - y[:, 0]
    controls = c[:, branch] - c[:, 0]
    fold = (a[:, 512].astype(int) + 155720000 - first) * 5 // (held - first)
    p, probe, model = crossfit(x, label, controls, fold, x[:1], label[:1])
    del model["held_mse"], model["held_mse_zero"]
    w = np.asarray(model["weights"])
    assert np.allclose(probe, x[:1] @ w[:, :-1].T + w[:, -1])
    table = np.full_like(p, np.nan)
    for j in range(5):
        mask = fold != j
        table[~mask] = lookup(label[mask], g[mask])[g[~mask]]
    assert np.isfinite(table).all()
    model.update({"table": lookup(label, g).tolist(), "branch": branch})
    return model, (p, table)


def predict(a, model):
    x, g = features(a)
    w = np.asarray(model["weights"])
    return x @ w[:, :-1].T + w[:, -1], np.asarray(model["table"])[g]


def assess(a, forecasts, method, spec, minimum):
    p = [*forecasts, (forecasts[0] + forecasts[1]) / 2][method]
    chosen = p @ SPEC[spec % 2] > MARGIN
    if spec == 2:
        chosen &= (p[:, 2] >= -0.02) & (p[:, 4] <= 0.01)
    y, _ = labels(a)
    d = (y[:, 1] - y[:, 0]) * chosen[:, None]
    v = d.mean(0)
    ok = (
        chosen.sum() >= minimum
        and v[0] > 0
        and v[2] >= -0.005
        and v[3] >= 0
        and v[4] <= 0.002
    )
    return {
        "method": method,
        "spec": spec,
        "positions": len(a),
        "changed": int(chosen.sum()),
        "eligible": bool(ok),
        "by_type": np.bincount(features(a[chosen])[1], minlength=10).tolist(),
        "delta": v.tolist(),
        "se": (d.std(0, ddof=1) / np.sqrt(len(d))).tolist(),
        "original_delta_totals": d.sum(0).tolist(),
    }


def run(a, h, first, held):
    models = []
    result = []
    advance = []
    for branch in (1, 2):
        model, forecasts = train(a, branch, first, held)
        models.append(model)
        oof = [assess(a, forecasts, m, j, 150) for m in range(3) for j in range(3)]
        candidates = [(v["method"], v["spec"]) for v in oof if v["eligible"]]
        tests = []
        if candidates:
            q = predict(h, model)
            tests = [assess(h, q, m, j, 30) for m, j in candidates]
            advance.extend(
                [[branch, v["method"], v["spec"]] for v in tests if v["eligible"]]
            )
        result.append({"branch": branch, "train": oof, "held": tests})
    return models, {
        "advance": advance,
        "runs": result,
        "preferences": SPEC.tolist(),
        "margin": MARGIN,
        "columns": COLS,
    }


if __name__ == "__main__":
    start = monotonic()
    folder = ROOT / "claim-reward"
    check(folder, start)
    assert not (folder / "fit.json").exists()
    models, report = run(*parts(folder), FIRST, HELD)
    save(
        folder / "model.json",
        {"models": models, "source": digest(folder / "samples.json")},
    )
    check(folder, start)
    report.update(
        {
            "first_held": HELD,
            "seconds": monotonic() - start,
            "model": digest(folder / "model.json"),
        }
    )
    save(folder / "fit.json", report)
    for r in report["runs"]:
        for part in ("train", "held"):
            for v in r[part]:
                print(
                    part,
                    r["branch"],
                    v["method"],
                    v["spec"],
                    v["changed"],
                    np.round(v["delta"][:5], 6),
                    round(v["se"][0], 6),
                )
    print("advance", report["advance"])
