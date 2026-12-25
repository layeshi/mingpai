"""Pool the original mates candidate and two matched controls after checking their parity."""

import gzip
import json

import numpy as np
from train_regional import ROOT, digest, parse, save


def compare(root):
    def read(path):
        return json.loads(path.read_text())

    parts = []
    all_rows = []
    weights = read(root / "mates-test/comparison.json")["items"][4]
    end = 180000000
    for name, index in [("mates", 4), ("commit", 0), ("eyes", 0)]:
        directory = root / (name + "-test")
        table = read(directory / "comparison.json")
        recheck = read(directory / "recheck.json")
        first, n = table["first"], table["count"]
        assert table["rule"] == "cs" and end <= first < first + n <= 200000000
        end = first + n
        w = table["items"][index]
        if w != weights:
            same = read(root / (name + "-parity") / "same.json")
            assert (
                same["items"] == [weights, w]
                and same["identical_non_timing_columns"] == [0, 1]
                and same["binary"] == table["binary"]
            )
        src = directory / f"cs-candidate-{index}.tsv.gz"
        assert digest(src) == table["tables"][src.name]
        groups = []
        for version in ("B13", "B14", "candidate"):
            path = (
                src
                if version == "candidate"
                else directory / "reference" / f"cs-base-{version}.tsv.gz"
            )
            data = np.asarray(parse(gzip.decompress(path.read_bytes()), first, n))
            stat = (
                recheck["arms"][index]
                if version == "candidate"
                else recheck["references"][version]
            )
            a = data[:, 2:9].reshape(n, 4, 7)
            assert a.sum((0, 1)).tolist() == [
                stat["totals"][key] for key in table["columns"]
            ]
            groups.append(a.mean(1))
        parts.append(
            {"name": name, "index": index, "first": first, "walls": n, "mode": w[23]}
        )
        all_rows.append(np.stack(groups, axis=1))
    array = np.concatenate(all_rows)
    report = {
        "development_only": True,
        "parts": parts,
        "weights": weights,
        "columns": table["columns"],
        "games_per_version": len(array) * 4,
    }
    for key, a in zip(
        ["B13", "B14", "candidate"], array.transpose(1, 0, 2), strict=True
    ):
        report[key] = a.mean(0).tolist()
    rng = np.random.default_rng(1591)
    summary = np.column_stack(
        (
            array[:, 1, 0],
            array[:, 2, :5],
            array[:, 2, 2] - array[:, 0, 2],
            array[:, 2, 3] - array[:, 0, 3],
        )
    )
    values = []
    for _ in range(100):
        idx = rng.integers(0, len(array), size=(50, len(array)))
        batch = np.stack([c[idx].mean(1) for c in summary.T], axis=1)
        batch[:, 0] = batch[:, 1] / batch[:, 0] - 1
        values.append(batch)
    report["relative"] = report["candidate"][0] / report["B14"][0] - 1
    report["paired_95"] = dict(
        zip(
            [
                "relative",
                "net",
                "win",
                "deal_in",
                "cost",
                "high",
                "deal_vs_B13",
                "cost_vs_B13",
            ],
            np.quantile(np.vstack(values), [0.025, 0.975], axis=0).T.tolist(),
            strict=True,
        )
    )
    save(root / "mates-three.json", report)
    print(report)


if __name__ == "__main__":
    compare(ROOT / "evidence/b15")
