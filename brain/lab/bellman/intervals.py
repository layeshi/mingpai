"""Resample four-seat paired walls; separate development milestones from acceptance."""

import gzip
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from actor.payments import decompose
from train_regional import digest, parse, save


def report(folder, reference=1):
    m = json.loads((folder / "comparison.json").read_text())
    assert (
        m["rule"] == "cs"
        and 180000000 <= m["first"] < m["first"] + m["count"] <= 200000000
    )

    def one(path):
        raw = np.asarray(
            parse(gzip.decompress(path.read_bytes()), m["first"], m["count"])
        )
        assert raw[:, 12:].max() < 500000
        d = decompose(raw)
        return np.column_stack(
            [
                d[k]
                for k in ("net", "win", "deal", "cost", "high", "big_self", "big_ron")
            ]
        )

    data = []
    for i in range(len(m["items"])):
        p = folder / f"cs-candidate-{i}.tsv.gz"
        assert digest(p) == m["tables"][p.name]
        data.append(one(p))
        assert np.array_equal(data[-1].mean(0)[:5], m["rows"][i][:5])
    b13, b14 = [one(folder / "reference" / f"cs-base-B{k}.tsv.gz") for k in (13, 14)]
    rng = np.random.default_rng(41031)
    matrix = np.stack([*data, b13, b14], axis=1)
    n = len(matrix)
    raw = matrix.reshape(n, -1)

    def summarize(a):
        v = a[:, :-2]
        gain = v[:, :, 0] / a[:, None, -1, 0] - 1
        return np.concatenate(
            [
                v,
                gain[:, :, None],
                v - a[:, reference : reference + 1],
                v[:, :, 2:4] - a[:, None, -2, 2:4],
            ],
            axis=2,
        )

    parts = []
    for _ in range(100):
        idx = rng.integers(n, size=(50, n))
        parts.append(
            summarize(
                np.stack([q[idx].mean(1) for q in raw.T], axis=1).reshape(50, -1, 7)
            )
        )
    values = summarize(matrix.mean(0, keepdims=True))[0]
    ci = np.percentile(np.concatenate(parts), [2.5, 97.5], axis=0).transpose(1, 2, 0)
    cols = ["net", "win", "deal", "cost", "high", "big_self", "big_ron"]
    doc = {
        "development_only": True,
        "seed": 41031,
        "resamples": 5000,
        "unit": "wall",
        "games_each": 4 * n,
        "B13": b13.mean(0).tolist(),
        "B14": b14.mean(0).tolist(),
        "columns": cols
        + ["gain"]
        + [k + "_vs794" for k in cols]
        + ["deal_vs13", "cost_vs13"],
        "means": values.tolist(),
        "intervals": ci.tolist(),
    }
    save(folder / "intervals.json", doc)
    for i, v in enumerate(values):
        print(i, np.round(v[:9], 6), np.round(ci[i, 8], 6))


if __name__ == "__main__":
    report(Path(sys.argv[1]))
