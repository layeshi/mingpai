"""Paired descriptive uncertainty across repeat screens of the same configuration.
The intervals are unadjusted for selection and cannot replace independent validation.
"""

from pathlib import Path
import json
import gzip
import numpy as np
from train_regional import digest, save, parse, ROOT
from pool_b15 import pool


def compare(root, names, out, rule="sc"):
    summary = pool(root, rule, names)
    draws = []
    for folder, idx in names:
        meta = json.loads((root / folder / "comparison.json").read_text())
        path = root / folder / f"{rule}-candidate-{idx}.tsv.gz"
        if meta["tables"][path.name] != digest(path):
            raise ValueError(path)

        def read(p, first=meta["first"], count=meta["count"]):
            return (
                np.array(parse(gzip.decompress(p.read_bytes()), first, count))[:, 2:7]
                .reshape(-1, 4, 5)
                .mean(1)
            )

        model = read(path)
        ref = root / folder / "reference"
        b13 = read(ref / f"{rule}-base-B13.tsv.gz")
        b14 = read(ref / f"{rule}-base-B14.tsv.gz")
        draws.append(
            np.column_stack(
                [
                    model,
                    model[:, 0] - b14[:, 0],
                    model[:, 0] - 1.15 * b14[:, 0],
                    model[:, 2] - b13[:, 2],
                    model[:, 3] - b13[:, 3],
                    b14[:, 0],
                ]
            )
        )
    data = np.vstack(draws)
    if not np.allclose(data.mean(0)[:5], summary["candidate"][:5]):
        raise ValueError("summary changed")
    rng = np.random.default_rng(1801)
    samples = []
    for _ in range(200):
        ids = rng.integers(len(data), size=(25, len(data)))
        samples.extend(data[ids].mean(1))
    a = np.asarray(samples)
    a[:, -1] = a[:, 5] / a[:, -1]
    keys = [
        "net",
        "win",
        "deal_in",
        "cost",
        "high",
        "gain_absolute",
        "margin",
        "deal_in_vs_B13",
        "cost_vs_B13",
        "relative",
    ]
    summary["unadjusted_development_ci"] = dict(
        zip(keys, np.percentile(a, [2.5, 97.5], axis=0).T.tolist())
    )
    summary["resample"] = dict(times=5000, seed=1801, unit="wall")
    save(out, summary)
    print(summary["relative"], summary["unadjusted_development_ci"], flush=True)


if __name__ == "__main__":
    p = ROOT / "evidence/b15"
    compare(p, [("direct-sc", 1), ("margin-sc", 0)], p / "direct-pooled.json")
    compare(p, [("finalists-policy", 3), ("open-weights", 0)], p / "policy-pooled.json")
    compare(
        p,
        [("direct-sc", 1), ("margin-sc", 0), ("test-limits", 1)],
        p / "direct-three.json",
    )
    compare(
        p, [("cs-expert-test", 1), ("blend-test-cs", 0)], p / "expert-two.json", "cs"
    )
    compare(p, [("blend-test-sc", 4), ("settle-sc", 6)], p / "blend-two.json")
    compare(
        p,
        [("blend-test-sc", 4), ("settle-sc", 6), ("gift-test", 0)],
        p / "blend-three.json",
    )
    compare(
        p,
        [
            ("cs-expert-test", 1),
            ("blend-test-cs", 0),
            ("temporal-test", 0),
            ("results-test", 0),
        ],
        p / "expert-four.json",
        "cs",
    )
