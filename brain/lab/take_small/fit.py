"""Fit early ordinary ron versus continued 762 play from public information."""

import os

os.environ["VECLIB_MAXIMUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

from time import monotonic

from expand import FIRST, HELD, parts
from paired_adjustment import crossfit
from samples import COLS, ROOT, check, digest, labels, np, save

MARGIN = 0.06
PREF = np.array(
    [
        [0.3, 1.05, 0, 0, 0, 0, 0, 0, 0, 0],
        [0.3, 1.05, 1.5, 4, -6, -0.6, 0, 1.5, 0, 0],
        [0.3, 1.05, 1.5, 4, -6, -0.6, 4, 0.5, 1, 0],
    ]
)


def inputs(a):
    x = a[:, :256].astype("d")
    # PASS leaves the current hand in place. Do not apply the conservative
    # no-high-wait rule to a hypothetical post-meld discard summary.
    guard = (x[:, 192] == 1) & (x[:, 85] == 0)
    z = np.column_stack(
        [
            x,
            a[:, 480:512],
            x[:, 80:90] * x[:, 200, None],
            x[:, 224:248] * x[:, 200, None],
        ]
    )
    assert z.shape[1] == 322
    return z, guard


def learn(a, replicas, first, held):
    features, _ = inputs(a)
    y = labels(a)
    d = (y[:, :, 1] - y[:, :, 0])[:, :replicas].mean(1)
    fold = (a[:, 512].astype(int) + 157400000 - first) * 5 // (held - first)
    oof, probe, m = crossfit(
        features, d, np.zeros((len(a), 16)), fold, features[:1], d[:1]
    )
    for key in ("controls", "held_mse", "held_mse_zero"):
        del m[key]
    m["replicas"] = replicas
    assert np.allclose(probe, predict(a[:1], m))
    return m, oof


def predict(a, m):
    x, _ = inputs(a)
    w = np.asarray(m["weights"])
    return x @ w[:, :-1].T + w[:, -1]


def evaluate(a, p, spec, protect, held):
    _, mask = inputs(a)
    change = p @ PREF[spec] > MARGIN
    if protect:
        change &= mask
    y = labels(a)
    d = (y[:, :, 1] - y[:, :, 0]) * change[:, None, None]
    avg = d.mean(1)
    v = avg.sum(0)
    raw = d[:, 0].sum(0)
    good = (
        change.sum() >= (15 if held else 100)
        and v[0] > 0
        and v[2] > 0
        and v[4] <= 0
        and -20 * v[3] <= v[2]
    )
    if held:
        good = good and raw[0] > 0 and raw[2] > 0
    return {
        "spec": spec,
        "protect": protect,
        "positions": len(a),
        "changed": int(change.sum()),
        "eligible": bool(good),
        "original": raw.tolist(),
        "mean_totals": v.tolist(),
        "se_per_position": (avg.std(0, ddof=1) / np.sqrt(len(a))).tolist(),
    }


def run(a, h, first, held):
    models = []
    runs = []
    advance = []
    for n in (1, 8):
        m, p = learn(a, n, first, held)
        models.append(m)
        train = [evaluate(a, p, j, k, False) for j in range(3) for k in range(2)]
        ok = [r for r in train if r["eligible"]]
        result = []
        if ok:
            pred = predict(h, m)
            result = [evaluate(h, pred, r["spec"], r["protect"], True) for r in ok]
            advance.extend(
                [[n, r["spec"], r["protect"]] for r in result if r["eligible"]]
            )
        runs.append({"replicas": n, "train": train, "held": result})
    return models, {
        "first_held": held,
        "columns": COLS,
        "preferences": PREF.tolist(),
        "margin": MARGIN,
        "runs": runs,
        "advance": advance,
    }


if __name__ == "__main__":
    folder = ROOT / "take-small"
    start = monotonic()
    check(folder, start)
    assert not (folder / "fit.json").exists()
    models, doc = run(*parts(folder), FIRST, HELD)
    save(
        folder / "model.json",
        {"models": models, "source": digest(folder / "samples.json")},
    )
    check(folder, start)
    doc.update({"model": digest(folder / "model.json"), "seconds": monotonic() - start})
    save(folder / "fit.json", doc)
    for run_info in doc["runs"]:
        for tag in ("train", "held"):
            for r in run_info[tag]:
                print(
                    tag,
                    run_info["replicas"],
                    r["spec"],
                    r["protect"],
                    r["changed"],
                    np.array(r["mean_totals"][:5]),
                    np.array(r["original"][:5]),
                )
    print("advance", doc["advance"])
