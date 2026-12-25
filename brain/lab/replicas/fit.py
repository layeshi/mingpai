"""Estimate the gain of an alternative fixed before seeing any continuations."""

import os

os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

from time import monotonic

from expand import FIRST, HELD, parts
from paired_adjustment import crossfit
from samples import COLS, POINTS, ROOT, check, digest, labels, np, save

PREF = np.array([[1.05, 0.3, 0, 0, 0, 0, 0, 0], [1.05, 0.3, 1.5, 4, -6, -0.6, 1.5, 0]])
MARGIN = 0.08


def features(a):
    # 496 action features + one direction bit. No seed, chosen sample
    # number, past evaluation results or simulation labels enter the fit.
    raw = a[:, :496].astype("d").reshape(-1, 2, 248)
    base = raw[:, 0]
    d = raw[:, 1] - base
    design = np.column_stack(
        [
            d[:, :96],
            d[:, 192:200],
            d[:, 212:248],
            base[:, 48:96],
            base[:, 192:248],
            a[:, 498],
            d[:, 224:248] * base[:, 200:201],
        ]
    )
    assert design.shape[1] == 269
    p = d[:, 224:].reshape(-1, 3, 8).mean(1)
    plain = p @ POINTS
    # Mean nominal bird multiplier across four seats. The raw targets
    # still retain the exact player-specific bonus on every continuation.
    prior = np.column_stack(
        [
            plain,
            1.5 * plain,
            p[:, :4].sum(1),
            p[:, 1] + p[:, 3],
            p[:, 4] + p[:, 5],
            p[:, 4] + 6 * p[:, 5],
            p[:, 3],
            p[:, 1],
        ]
    )
    return design, prior


def predict(a, model):
    x, prior = features(a)
    w = np.asarray(model["weights"])
    return x @ w[:, :-1].T + w[:, -1] + prior * int(model["residual"])


def train(a, residual, first, held):
    x, prior = features(a)
    y = labels(a).mean(1)[:, :8] - prior * residual
    # Continuations were already averaged per wall. No draw control is added.
    fold = (a[:, 496].astype(int) + 155200000 - first) * 5 // (held - first)
    oof, probe, model = crossfit(x, y, np.zeros((len(y), 16)), fold, x[:1], y[:1])
    for key in ("controls", "held_mse", "held_mse_zero"):
        del model[key]
    model["residual"] = bool(residual)
    assert np.allclose(predict(a[:1], model), probe + prior[:1] * residual)
    return model, oof + prior * residual


def assess(a, p, spec, minimum):
    changed = p @ PREF[spec] > MARGIN
    delta = labels(a) * changed[:, None, None]
    d = delta.mean(1)
    gain = d.mean(0)
    return {
        "spec": spec,
        "n": len(a),
        "changed": int(changed.sum()),
        "eligible": bool(changed.sum() >= minimum and gain[1] > 0 and gain[4] <= 0.002),
        "expected": (p * changed[:, None]).mean(0).tolist(),
        "delta": gain.tolist(),
        "se": (d.std(0, ddof=1) / np.sqrt(len(d))).tolist(),
        "original": delta[:, 0].mean(0).tolist(),
    }


def run(train_set, held_set, first, held):
    runs = []
    models = []
    advance = []
    for scope in (-1, 0, 1):
        a = train_set if scope == -1 else train_set[train_set[:, 498] == scope]
        for residual in (False, True):
            model, p = train(a, residual, first, held)
            idx = len(models)
            model["scope"] = scope
            models.append(model)
            for mode in (0, 1):
                if scope not in (-1, mode):
                    continue
                mask = a[:, 498] == mode
                for j in range(len(PREF)):
                    r = assess(a[mask], p[mask], j, 100)
                    entry = {"model": idx, "mode": mode, "train": r}
                    if r["eligible"]:
                        h = held_set[held_set[:, 498] == mode]
                        q = assess(h, predict(h, model), j, 25)
                        entry["held"] = q
                        if q["eligible"]:
                            advance.append([idx, mode, j])
                    runs.append(entry)
    return models, runs, advance


def fit(folder):
    start = monotonic()
    check(folder, start)
    assert not (folder / "fit.json").exists()
    a, h = parts(folder)
    models, runs, advance = run(a, h, FIRST, HELD)
    check(folder, start)
    save(
        folder / "model.json",
        {"input": digest(folder / "samples.json"), "models": models},
    )
    save(
        folder / "fit.json",
        {
            "model": digest(folder / "model.json"),
            "columns": COLS,
            "preferences": PREF.tolist(),
            "margin": MARGIN,
            "runs": runs,
            "advance": advance,
            "first_held": HELD,
            "seconds": monotonic() - start,
        },
    )
    for item in runs:
        for part in ("train", "held"):
            if part not in item:
                continue
            d = item[part]
            print(
                item["model"],
                item["mode"],
                d["spec"],
                part,
                d["changed"],
                np.round(d["delta"][1:5], 6),
                round(d["se"][1], 6),
            )
    print("advance", advance)


if __name__ == "__main__":
    fit(ROOT / "replicas")
