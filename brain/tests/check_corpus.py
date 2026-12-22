"""Check metadata and split leakage, never open held-out decision answers."""
from collections import Counter
import json
from pathlib import Path
import sys

SPLITS = {"development", "validation", "sealed"}
FIELDS = {"id", "category", "rule", "source", "usage", "game", "wall", "family",
          "parent", "split", "file", "reference"}
ROOT = Path(__file__).resolve().parents[1]


def check(data):
    categories = data["categories"]
    if len(categories) != 9 or sum(categories.values()) != 65000:
        raise ValueError("unexpected category targets")
    index, groups, counts = {}, {}, Counter()
    for row in data["samples"]:
        if FIELDS - row.keys() or any(not isinstance(row[k], str) or not row[k].strip()
                                      for k in FIELDS - {"wall", "parent"}):
            raise ValueError("incomplete metadata")
        if row["id"] in index or row["split"] not in SPLITS or row["category"] not in categories:
            raise ValueError("duplicate ID, unknown split or category")
        if row["usage"] == "local-regression" and row["split"] != "development":
            raise ValueError("regression data in evaluation split")
        index[row["id"]] = row
        counts[row["category"]] += 1
        for key in ("game", "wall", "family", "file"):
            value = row[key]
            if value is None and key == "wall":
                continue
            if not isinstance(value, str) or not value.strip():
                raise ValueError("empty group")
            if groups.setdefault((key, value), row["split"]) != row["split"]:
                raise ValueError("split leak: " + key)
    for row in index.values():
        lineage = {row["id"]}
        while row["parent"] is not None:
            parent = index.get(row["parent"])
            if not parent or parent["id"] in lineage or parent["split"] != row["split"]:
                raise ValueError("invalid lineage")
            lineage.add(parent["id"])
            row = parent
    return {k: counts[k] for k in categories}


def test_leaks(data):
    first = dict(data["samples"][0], usage="synthetic", wall="w1")
    other = dict(first, id="another", game="g2", wall="w2", family="f2", file="b.view",
                 split="sealed")
    check(dict(data, samples=[first, other]))
    for key in ("game", "wall", "family", "file", "parent"):
        bad = {**other, key: first["id"] if key == "parent" else first[key]}
        try:
            check(dict(data, samples=[first, bad]))
        except ValueError:
            continue
        raise AssertionError("uncaught split leak: " + key)


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "fixtures/corpus.json"
    data = json.loads(path.read_text())
    print(check(data))
    if len(sys.argv) == 1:
        test_leaks(data)
        print("5 split-leak checks passed")
