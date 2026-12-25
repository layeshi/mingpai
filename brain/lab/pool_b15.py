"""Pool a single configuration over disjoint development screens, including all controls."""

import gzip
import json

import numpy as np
from train_regional import ROOT, parse, save


def pool(directory, rule, paths):
    evidence = []
    weights = None
    ranges = []
    for name, idx in paths:
        group = directory / name
        info = json.loads((group / "comparison.json").read_text())
        if info["rule"] != rule or not info["rows"]:
            raise ValueError(name)
        if weights is None:
            weights = info["items"][idx]
        elif weights != info["items"][idx]:
            raise ValueError("different configurations")
        first, count = info["first"], info["count"]
        if (
            first < 180000000
            or first + count > 200000000
            or any(a < first + count and first < b for a, b in ranges)
        ):
            raise ValueError("reused or nondevelopment walls")
        ranges.append((first, first + count))
        entry = {
            "folder": name,
            "index": idx,
            "first": first,
            "games": count * 4,
            "binary": info["binary"],
        }
        for ref in ("B13", "B14"):
            raw = gzip.decompress(
                (group / "reference" / f"{rule}-base-{ref}.tsv.gz").read_bytes()
            )
            entry[ref] = np.array(parse(raw, first, count))[:, 2:9].sum(0).tolist()
        x = np.asarray(info["rows"][idx]) * entry["games"]
        if np.max(abs(x - x.round())) > 1e-6:
            raise ValueError("fractional counts")
        entry["candidate"] = x.round().astype(int).tolist()
        evidence.append(entry)
    n = sum(a["games"] for a in evidence)
    result = {
        "rule": rule,
        "development_only": True,
        "weights": weights,
        "parts": evidence,
        "games": n,
        "columns": info["columns"],
    }
    for name in ("B13", "B14", "candidate"):
        result[name] = (np.sum([e[name] for e in evidence], axis=0) / n).tolist()
    result["relative"] = result["candidate"][0] / result["B14"][0] - 1
    return result


if __name__ == "__main__":
    evidence = ROOT / "evidence/b15"
    sources = [("finalists-sc", 2), ("incoming-second", 4), ("clearing", 0)]
    result = pool(evidence, "sc", sources)
    save(evidence / "teacher-screens.json", result)
    print(result["games"], result["relative"])
    for k in ["B13", "B14", "candidate"]:
        print(k, result[k])
