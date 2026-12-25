"""Audit archived development tables and summarize paired changes versus the first arm."""

import gzip
import json
import sys
from pathlib import Path
import numpy as np
from train_regional import digest, parse, save
from verify_balance import gates


def inspect(folder):
    meta = json.loads((folder / "comparison.json").read_text())
    rule = meta["rule"]
    if not (180000000 <= meta["first"] and meta["first"] + meta["count"] <= 200000000):
        raise ValueError("development only")

    def rows(path):
        data = np.asarray(
            parse(gzip.decompress(path.read_bytes()), meta["first"], meta["count"])
        )
        if np.any((data[:, 4] > 0) != (data[:, 5] > 0)) or np.any(
            data[:, 6] > data[:, 3]
        ):
            raise ValueError(path)
        return data[:, 2:9].reshape(-1, 4, 7)

    def stats(a):
        return dict(
            games=len(a) * 4,
            totals=dict(zip(meta["columns"], a.sum(axis=(0, 1)).tolist())),
        )

    controls = {
        key: stats(rows(folder / "reference" / f"{rule}-base-{key}.tsv.gz"))
        for key in ["B13", "B14"]
    }
    result = {
        "development_only": True,
        "columns": meta["columns"],
        "references": controls,
        "arms": [],
    }
    for i, w in enumerate(meta["items"]):
        p = folder / f"{rule}-candidate-{i}.tsv.gz"
        if digest(p) != meta["tables"][p.name]:
            raise ValueError(p)
        a = rows(p)
        if not np.array_equal(a.mean(axis=(0, 1)), meta["rows"][i]):
            raise ValueError("summary changed")
        if i == 0:
            anchor = a
        delta = (a - anchor).mean(1)
        current = stats(a)
        test = gates(rule, dict(controls, balance=current))
        gain = current["totals"]["net"] / controls["B14"]["totals"]["net"] - 1
        item = dict(
            current,
            index=i,
            weights=w,
            checks=test,
            relative_gain=gain,
            changes=delta.mean(0).tolist(),
            paired_se=(delta.std(0, ddof=1) / np.sqrt(len(a))).tolist(),
        )
        result["arms"].append(item)
        print(
            i,
            a.mean(axis=(0, 1))[:5].round(5),
            round(gain, 4),
            [k for k, v in test.items() if not v],
        )
    save(folder / "recheck.json", result)


if __name__ == "__main__":
    inspect(Path(sys.argv[1]))
