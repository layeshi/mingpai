"""B15 development only. Shared walls, each player in all four seats."""

import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from train_regional import digest, parse, save

BINARY = Path("build/cs-v2/regional_score")


def screen(name, rule, first, count, items, lineup="base"):
    assert 180000000 <= first and first + count <= 200000000
    start = time.monotonic()
    path = Path("build/b15") / (name + ".json")
    info = {
        "binary": digest(BINARY),
        "first": first,
        "count": count,
        "rule": rule,
        "version": "cs-v2" if rule == "cs" else "sc-v1",
        "lineup": lineup,
        "items": items,
        "rows": [],
    }

    def run(job):
        i, p, n = job
        entry = items[i]
        mode = entry if isinstance(entry, str) else "balance"
        w = [] if isinstance(entry, str) else list(entry) + [0] * (24 - len(entry))
        assert (
            not path.with_suffix(".stop").exists()
            and not (path.parent / "stop").exists()
        )
        a = subprocess.check_output(
            [BINARY, "cs-v2" if rule == "cs" else rule, str(p), str(n), mode, lineup],
            input=" ".join(map(str, w)).encode(),
            timeout=start + 3600 - time.monotonic(),
        )
        return np.array(parse(a, p, n))

    with ThreadPoolExecutor(8) as pool:
        jobs = [
            (i, j, min(first + count - j, 256))
            for i in range(len(items))
            for j in range(first, first + count, 256)
        ]
        parts = iter(pool.map(run, jobs))
        for i, item in enumerate(items):
            a = np.concatenate([next(parts) for j in range(first, first + count, 256)])
            row = a[:, 2:9].mean(0).tolist()
            peak = a[:, -2:].max().item()
            info["rows"].append([*row, peak])
            info["elapsed"] = time.monotonic() - start
            print(
                i,
                *[f"{v:.5f}" for v in row],
                peak,
                item,
                round(info["elapsed"], 2),
                flush=True,
            )
            assert digest(BINARY) == info["binary"]
            save(path, info)
    return info["rows"]


if __name__ == "__main__":
    screen(
        "opening",
        "sc",
        180000000,
        8192,
        ["B14", [1, 0], [0, 1], [1, 1], [1, 1, 100, 200, 50], [1, 1, 200, 400, 0]],
    )
