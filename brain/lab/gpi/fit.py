"""Generalized policy improvement from state-matched action and continuation returns."""

import os

os.environ["VECLIB_MAXIMUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

from time import monotonic

from expand import FIRST, HELD, parts
from paired_adjustment import crossfit
from samples import COLS, ROOT, check, digest, labels, np, save

PREF = np.array(
    [[1.05, 0, 0, 0, 0, 0, 0, 0, 0.3], [1.05, 1.5, 4, -6, -0.6, 0, 1.5, 0, 0.3]]
)
MARGIN = 0.06


def inputs(a):
    raw = a[:, :768].reshape(-1, 3, 256).astype("d")
    x = np.concatenate([raw[:, :, :96], raw[:, :, 192:]], axis=2)
    key = a[:, 777:780].astype(int)
    b, c = key[:, 1], key[:, 2]
    z = np.column_stack(
        [x[:, 0], x[:, 1] - x[:, 0], x[:, 2] - x[:, 0], b == 0, c == 0, b == c]
    )
    assert z.shape == (len(a), 483)
    return z, key


def complete(p, key):
    # A move suggested by two players is still a single action under each continuation.
    return p[np.arange(len(key))[:, None], key]


def train(a, first, held, start):
    x, key = inputs(a)
    y, c = labels(a)
    fold = (a[:, 768].astype(int) + 155260000 - first) * 5 // (held - first)
    p = np.zeros_like(y)
    models = []
    for j in range(1, 9):
        check(ROOT, start)
        i, k = divmod(j, 3)
        used = key[:, i] == i
        dy = y[used, i, k] - y[used, 0, 0]
        dc = c[used, i, k] - c[used, 0, 0]
        oof, probe, model = crossfit(x[used], dy, dc, fold[used], x[used][:1], dy[:1])
        del model["held_mse"], model["held_mse_zero"]
        w = np.asarray(model["weights"])
        assert np.allclose(probe, x[used][:1] @ w[:, :-1].T + w[:, -1])
        model.update({"action": i, "continuation": k, "rows": int(used.sum())})
        models.append(model)
        p[used, i, k] = oof
    return models, complete(p, key)


def predict(a, models):
    x, key = inputs(a)
    p = np.zeros((len(a), 3, 3, 9))
    for m in models:
        w = np.asarray(m["weights"])
        p[:, m["action"], m["continuation"]] = x @ w[:, :-1].T + w[:, -1]
    return complete(p, key)


def choose(key, p, mode, spec):
    q = p @ PREF[spec]
    assert q.shape == (len(key), 3, 3)
    if mode == 0:
        score = q.max(axis=2)
    elif mode == 1:
        score = q.mean(axis=2)
    elif mode == 2:
        score = (q - q[:, :1]).min(axis=2)
    else:
        raise ValueError("unknown comparison")
    score[:, 0] += MARGIN
    score[key != np.arange(3)] = -np.inf
    return score.argmax(1)


def assess(a, p, mode, spec, minimum):
    key = a[:, 777:780].astype(int)
    choice = choose(key, p, mode, spec)
    y, _ = labels(a)
    delta = y[np.arange(len(y)), choice] - y[:, 0]
    assert not np.any(delta[choice == 0])
    gain = delta.mean(0)
    n = int((choice != 0).sum())
    ok = (
        n >= minimum
        and gain[0, 8] > 0
        and gain[0, 3] <= 0.002
        and gain[1:, 8].max() > 0
    )
    return {
        "mode": mode,
        "spec": spec,
        "positions": len(y),
        "changed": n,
        "eligible": bool(ok),
        "by_proposal": np.bincount(choice, minlength=3).tolist(),
        "delta": gain.tolist(),
        "se": (delta.std(0, ddof=1) / np.sqrt(len(y))).tolist(),
    }


def run(a, h, first, held, start):
    models, p = train(a, first, held, start)
    oof = [assess(a, p, m, j, 150) for m in range(3) for j in range(2)]
    pairs = [(r["mode"], r["spec"]) for r in oof if r["eligible"]]
    results = []
    if pairs:
        q = predict(h, models)
        results = [assess(h, q, m, j, 30) for m, j in pairs]
    advance = [[r["mode"], r["spec"]] for r in results if r["eligible"]]
    return models, {
        "train": oof,
        "held": results,
        "advance": advance,
        "columns": COLS,
        "order": ["762", "794", "B14"],
        "preferences": PREF.tolist(),
        "margin": MARGIN,
    }


if __name__ == "__main__":
    start = monotonic()
    folder = ROOT / "gpi"
    check(folder, start)
    assert not (folder / "fit.json").exists()
    models, report = run(*parts(folder), FIRST, HELD, start)
    save(
        folder / "model.json",
        {"models": models, "input": digest(folder / "samples.json")},
    )
    report.update(
        {"seconds": monotonic() - start, "model": digest(folder / "model.json")}
    )
    check(folder, start)
    save(folder / "fit.json", report)
    for key in ["train", "held"]:
        for r in report[key]:
            d = np.asarray(r["delta"])
            print(
                key,
                r["mode"],
                r["spec"],
                r["changed"],
                np.round(d[:, 8], 6),
                round(r["se"][0][8], 6),
                np.round(d[0, 1:4], 5),
            )
    print("advance", report["advance"])
