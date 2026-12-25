"""Estimate the incremental effect of a hypothetical call at each relative seat."""

import os

os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
import sys
from pathlib import Path
from time import monotonic

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "continuation"))
import json

from learn import BIAS, LEVELS, regress
from turns import check, collect, digest, read_turns, report, save


def fit(a):
    a = a.astype("d")
    where = a[:, 322].astype(int) - 1
    # Train the conditional value for each caller. At play time all three are evaluated.
    ctx = a[:, 224:320].reshape(-1, 3, 32)[np.arange(len(a)), where]
    x = np.column_stack([a[:, :224], ctx])
    x[:, BIAS] = 1.0
    delta = a[:, 328:360] - a[:, 360:]
    raw = delta[:, :8]
    adj = delta[:, 8:24]
    offset = a[:, 320] + 153710000 - 153730000
    assert offset.min() >= 0 and offset.max() < 48000
    test = offset >= 44000
    fold = offset // 8800
    predictions = np.zeros((len(LEVELS), len(a), 8))
    for i in range(5):
        use = (~test) & (fold != i)
        val = fold == i
        fits, _ = regress(x[use], raw[use], adj[use])
        predictions[:, val] = x[val] @ np.asarray(fits)
    mse = np.square(predictions[:, ~test] - raw[~test]).mean(1)
    pick = mse.argmin(0)
    oof = np.column_stack([predictions[p, ~test, j] for j, p in enumerate(pick)])
    scale = ((oof * raw[~test]).sum(0) / (oof**2).sum(0).clip(1.0e-10)).clip(0, 1)
    fits, c = regress(x[~test], raw[~test], adj[~test])
    coef = np.column_stack([fits[p][:, j] for j, p in enumerate(pick)]) * scale
    y = raw[test]
    pred = x[test] @ coef
    byseat = np.stack([raw[(where == i) & ~test].mean(0) for i in range(3)])
    assert np.isfinite(pred).all()
    return {
        "train": int((~test).sum()),
        "held": int(test.sum()),
        "models": [{"weights": coef.T.tolist()}, {"weights": byseat.T.tolist()}],
        "levels": LEVELS,
        "index": pick.tolist(),
        "scale": scale.tolist(),
        "errors": mse.tolist(),
        "correction": c.tolist(),
        "baseline": byseat.tolist(),
        "held_mse": {
            "zero": np.square(y).mean(0).tolist(),
            "seat": np.square(y - byseat[where[test]]).mean(0).tolist(),
            "model": np.square(y - pred).mean(0).tolist(),
        },
    }


def run(binary):
    start = monotonic()
    out = Path("build/b15/position-effects")
    check(out, start)
    if (out / "samples.json").exists():
        plan = json.loads((out / "plan.json").read_text())
        assert digest(binary) == plan["binary"] and plan["first"] == 153730000
        manifest = json.loads((out / "samples.json").read_text())["hashes"]
        assert len(manifest) == 384
        paths = [out / f"{i}.raw" for i in range(153730000, 153778000, 125)]
        assert all(digest(p) == manifest[p.name] for p in paths)
    else:
        paths = collect(binary, 153730000, 48000, 125, out, start, workers=2)
    a = np.concatenate(
        [read_turns(p, 153730000 + i * 125, 125) for i, p in enumerate(paths)]
    )
    check(out, start)
    r = fit(a)
    baseline = np.zeros((8, 256))
    baseline[:, 240:243] = np.array(r["baseline"]).T
    r["models"][1]["weights"] = baseline.tolist()
    lines = ["constexpr float csPosition[2][8][256] = {"]
    for m in r["models"]:
        lines.append("{")
        for row in m["weights"]:
            lines.append("{" + ",".join(f"{q:.8e}f" for q in row) + "},")
        lines.append("},")
    lines.append("};")
    (out / "csPosition.inc").write_text("\n".join(lines) + "\n")
    r["seconds"] = monotonic() - start
    save(out / "csPosition.json", r)
    train = a[:, 320].astype(np.int64) + 153710000 < 153774000
    assert int(train.sum()) == r["train"] and int((~train).sum()) == r["held"]
    groups = {"train": report(a[train]), "held": report(a[~train])}
    save(out / "effects.json", groups)
    print(r["train"], r["held"], r["held_mse"], r["seconds"], flush=True)
    for k, v in groups["held"].items():
        print(k, v["n"], v["mean"][0], v["se"][0], v["mean"][9])


if __name__ == "__main__":
    run(Path(sys.argv[1]))
