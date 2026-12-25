"""Report actual full-game outcomes on the prespecified starting-hand subgroup."""

import gzip
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from train_regional import ROOT, digest, parse, save


def analyze(folder, binary, two_pairs=False):
    m = json.loads((folder / "comparison.json").read_text())
    rule, first, count = m["rule"], m["first"], m["count"]
    if rule != "cs" or not 180000000 <= first < first + count <= 200000000:
        raise ValueError("development only")
    shape = np.loadtxt(
        io.BytesIO(
            subprocess.check_output([binary, str(first), str(count)], timeout=120)
        ),
        dtype=int,
    )
    target = (shape[:, 2] < 3) & (shape[:, 5] >= 7)
    if two_pairs:
        target = shape[:, 2] == 2
    report = {
        "description": "Exactly two kinds with multiple copies"
        if two_pairs
        else "Initial dominant suit >= 7, fewer than 3 kinds with multiple copies",
        "target": int(target.sum()),
        "other": int((~target).sum()),
        "arms": [],
    }
    for k in range(len(m["items"])):
        p = folder / f"cs-candidate-{k}.tsv.gz"
        if digest(p) != m["tables"][p.name]:
            raise ValueError(p)
        a = np.asarray(parse(gzip.decompress(p.read_bytes()), first, count))
        assert np.array_equal(a[:, :2], shape[:, :2])
        assert np.array_equal(a[:, 2:7].mean(0), m["rows"][k][:5])
        if not k:
            base = a
        entry = {"index": k}
        for label, mask in (("target", target), ("other", ~target)):
            changes = a[:, 2:7] - base[:, 2:7]
            by_wall = (changes * mask[:, None]).reshape(-1, 4, 5).sum(1)
            mean = by_wall.sum(0) / mask.sum()
            residual = by_wall - mean * mask.reshape(-1, 4).sum(1)[:, None]
            se = residual.std(0, ddof=1) * np.sqrt(count) / mask.sum()
            entry[label] = {
                "means": a[mask, 2:7].mean(0).tolist(),
                "delta": mean.tolist(),
                "paired_se": se.tolist(),
                "changed": int(np.any(changes[mask], axis=1).sum()),
            }
        print(
            k,
            np.round(entry["target"]["delta"], 5),
            np.round(entry["other"]["delta"], 5),
        )
        report["arms"].append(entry)
    save(folder / "by-hand.json", report)


if __name__ == "__main__":
    analyze(
        ROOT / "evidence/b15" / sys.argv[1],
        Path(sys.argv[2]),
        "--two-pairs" in sys.argv,
    )
