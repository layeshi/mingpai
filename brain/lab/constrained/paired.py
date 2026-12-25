"""Paired evaluation of adaptive checkpoints relative to their actual shared parent."""

import gzip
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from constrained.screen import designs
from train_regional import digest, parse, save


def inspect(root, large, distinct=False):
    tag = "distinct" if distinct else "adaptive"
    first = 184250000 if distinct else 184210000
    controls = 5 if distinct else 3
    items = designs(distinct)
    folder = root / (tag + ("-large" if large else "-test"))
    doc = json.loads((folder / "comparison.json").read_text())
    idx = list(range(len(items)))
    if large:
        p = root / (tag + "-test")
        assert (
            json.loads((p / "comparison.json").read_text())["binary"] == doc["binary"]
        )
        idx = (
            list(range(controls))
            + json.loads((p / "selected.json").read_text())["indices"]
        )
    assert doc["items"] == [items[i] for i in idx]
    n = doc["count"]
    assert n == (16384 if large else 8192) and doc["first"] == (
        first + 20000 if large else first
    )
    a = []
    for i in range(len(idx)):
        path = folder / f"cs-candidate-{i}.tsv.gz"
        assert digest(path) == doc["tables"][path.name]
        raw = np.array(parse(gzip.decompress(path.read_bytes()), doc["first"], n))
        assert (
            np.array_equal(raw[:, 2:9].mean(0), doc["rows"][i])
            and (raw[:, 12:] < 500000).all()
        )
        if i == 0:
            ids = raw[:, :2]
        assert np.array_equal(raw[:, :2], ids)
        plain = raw[:, 2] - raw[:, 9] - raw[:, 10]
        assert np.array_equal(plain >= 6, raw[:, 6])
        a.append(
            np.column_stack([raw[:, 2:7], plain == 18, plain == 6, plain])
            .reshape(n, 4, 8)
            .mean(1)
        )
    pairs = [(i, 2) for i in range(3, len(a))]
    if distinct:
        pairs.extend((i, idx[i] - 2) for i in range(5, len(a)))
    d = np.stack([a[i] - a[j] for i, j in pairs], axis=1)
    rng = np.random.default_rng(181901)
    samples = []
    for _ in range(100):
        u = rng.integers(n, size=(50, n))
        weights = np.stack([np.bincount(j, minlength=n) for j in u]).astype("d")
        samples.append((weights @ d.reshape(n, -1) / n).reshape(50, len(pairs), 8))
    ci = np.percentile(np.concatenate(samples), [2.5, 97.5], axis=0).transpose(1, 2, 0)
    result = {
        "development_only": True,
        "parent": 785,
        "versions": [items[idx[i]][-1] for i, j in pairs],
        "games_each": n * 4,
        "columns": [
            "net",
            "win",
            "deal",
            "cost",
            "high",
            "big_self",
            "big_ron",
            "plain",
        ],
        "resamples": 5000,
        "seed": 181901,
        "unit": "wall",
        "deltas": d.mean(0).tolist(),
        "intervals": ci.tolist(),
    }
    if distinct:
        del result["parent"]
        result["references"] = [items[idx[j]][-1] for i, j in pairs]
    save(folder / ("paired.json" if distinct else "vs-785.json"), result)
    for v, m, c in zip(result["versions"], d.mean(0), ci, strict=True):
        print(v, np.round(m[:5], 6), np.round(c[0], 6))


if __name__ == "__main__":
    assert set(sys.argv[1:]) <= {"--large", "--distinct"}
    inspect(Path("brain/evidence/b15"), "--large" in sys.argv, "--distinct" in sys.argv)
