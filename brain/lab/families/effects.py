"""Compute matched marginal effects of each assignment across the other choices."""

import gzip
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bellman.intervals import report
from screen import digest, save, selector
from train_regional import parse

if __name__ == "__main__":
    folder = Path("brain/evidence/b15/families-test")
    doc = json.loads((folder / "comparison.json").read_text())
    assert doc["items"] == [selector(k) for k in range(16)]
    report(folder, reference=15)
    all_rows = []
    for k in range(16):
        f = folder / f"cs-candidate-{k}.tsv.gz"
        assert digest(f) == doc["tables"][f.name]
        a = np.asarray(
            parse(gzip.decompress(f.read_bytes()), doc["first"], doc["count"])
        )
        all_rows.append(a[:, 2:7].reshape(-1, 4, 5).mean(1))
    raw = np.stack(all_rows)
    effects = {
        "columns": doc["columns"][:5],
        "positive": "794 minus 762",
        "development_only": True,
    }
    for bit, key in enumerate(["discard", "chow", "pung_kong", "win_show"]):
        mask = np.arange(16) & (1 << bit) > 0
        d = (raw[mask] - raw[~mask]).mean(0)
        effects[key] = {
            "change": d.mean(0).tolist(),
            "se": (d.std(0, ddof=1) / np.sqrt(len(d))).tolist(),
        }
        print(key, effects[key])
    save(folder / "effects.json", effects)
