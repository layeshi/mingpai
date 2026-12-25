"""Predeclared paired comparisons on full, unmodified development games."""

import gzip
import json
from pathlib import Path

import numpy as np
from screen import designs
from train_regional import digest, parse, save


def contrast(d):
    rng = np.random.default_rng(180415)
    draws = []
    for _ in range(100):
        idx = rng.integers(len(d), size=(50, len(d)))
        draws.append(np.array([v[idx].mean(1) for v in d.T]).T)
    reps = np.concatenate(draws)
    return {
        "mean": d.mean(0).tolist(),
        "se": (d.std(0, ddof=1) / np.sqrt(len(d))).tolist(),
        "intervals": np.percentile(reps, [2.5, 97.5], axis=0).T.tolist(),
    }


def compare(folder):
    meta = json.loads((folder / "comparison.json").read_text())
    assert meta["rule"] == "cs" and meta["items"] == designs()
    assert meta["first"] == 183750000 and meta["count"] == 4096
    rows = []
    for i in range(len(meta["items"])):
        path = folder / f"cs-candidate-{i}.tsv.gz"
        assert digest(path) == meta["tables"][path.name]
        raw = np.asarray(
            parse(gzip.decompress(path.read_bytes()), meta["first"], meta["count"])
        )
        assert np.array_equal(raw[:, 2:9].mean(0), meta["rows"][i])
        assert (raw[:, 12:] < 500000).all()
        plain = raw[:, 2] - raw[:, 9] - raw[:, 10]
        assert np.array_equal(plain >= 6, raw[:, 6])
        assert np.array_equal(plain > 0, raw[:, 3])
        data = np.column_stack([raw[:, 2:7], plain, plain == 3, plain == 18])
        rows.append(data.reshape(-1, 4, 8).mean(1))
    out = {
        "development_only": True,
        "walls": meta["count"],
        "resamples": 5000,
        "seed": 180415,
        "columns": meta["columns"][:5] + ["plain", "small_self", "big_self"],
    }
    for i, j in [(3, 2), (3, 1), (5, 4)]:
        row = contrast(rows[i] - rows[j])
        print(i, j, row["mean"], row["intervals"][0])
        out[f"{i}_minus_{j}"] = row
    save(folder / "pairs.json", out)


if __name__ == "__main__":
    compare(Path("brain/evidence/b15/futures-test"))
