"""Replay high-scoring wins from starting-shape.json with the same four seats."""

import gzip
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from train_regional import ROOT, digest, parse, save


def collect(binary):
    root = ROOT / "evidence/b15"

    def replay(part):
        if Path("build/b15/stop").exists():
            raise RuntimeError("stop requested")
        folder = root / part["folder"]
        n = part["walls"]
        first = part["first"]
        src = folder / f"cs-candidate-{part['index']}.tsv.gz"
        m = json.loads((folder / "comparison.json").read_text())
        assert digest(src) == m["tables"][src.name]
        requests = []
        for model, p in [(14, folder / "reference/cs-base-B14.tsv.gz"), (15, src)]:
            a = np.asarray(parse(gzip.decompress(p.read_bytes()), first, n))
            if model == 15:
                assert np.array_equal(a[:, 2:7].mean(0), m["rows"][part["index"]][:5])
            for row in a[a[:, 6] == 1]:
                raw = row[2] - row[9] - row[10]
                assert raw in (6, 18)
                requests.append([row[0], row[1], model, row[2], int(raw == 18)])
        text = "".join(" ".join(map(str, row)) + "\n" for row in requests)
        out = subprocess.check_output([binary], input=text, text=True, timeout=850)
        rows = np.loadtxt(out.splitlines(), dtype=int)
        assert np.array_equal(rows[:, :4], np.asarray(requests)[:, [0, 1, 2, 4]])
        print(part["folder"], len(rows), flush=True)
        return rows

    groups = json.loads((root / "starting-shape.json").read_text())["groups"]
    with ThreadPoolExecutor(3) as pool:
        data = np.vstack(list(pool.map(replay, groups)))
    report = {
        "development_only": True,
        "games_per_model": sum(4 * p["walls"] for p in groups),
        "replayed": len(data),
        "binary": digest(binary),
    }
    for key, filter_ in [("all", np.ones(len(data), bool)), ("two", data[:, 4] == 2)]:
        report[key] = {}
        for k in [14, 15]:
            rows = data[filter_ & (data[:, 2] == k)]
            stats = {}
            for label, mask in [("pung", 1), ("seven", 2), ("flush", 4), ("any", 7)]:
                sub = rows[(rows[:, 5] & mask) != 0]
                stats[label] = [
                    len(sub),
                    int(sub[:, 3].sum()),
                    len(sub) - int(sub[:, 3].sum()),
                ]
            p = rows[(rows[:, 5] & 1) != 0]
            stats["pung_by_open_sets"] = np.bincount(p[:, 8], minlength=5).tolist()
            stats["pung_on_eye"] = int(p[:, 9].sum())
            stats["pung_on_258"] = int(p[:, 10].sum())
            report[key][str(k)] = stats
            print(key, k, stats, flush=True)
    save(root / "high-replay.json", report)


if __name__ == "__main__":
    collect(Path(sys.argv[1]))
