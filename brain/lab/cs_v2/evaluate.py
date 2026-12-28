"""Score frozen Changsha policies on cs-v2 walls only, one row per seat."""

import argparse
import datetime
import gzip
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train_regional import COLUMNS, ROOT, digest, parse, save
from train_value import check

EVIDENCE = ROOT / "evidence/cs-v2"
RETAINED = ROOT / "evidence/b15/retained"
BASELINES = ["B13", "B14", "762", "794"]


def policy(name):
    if name in ("762", "794"):
        return "balance", (RETAINED / f"cs-{name}.txt").read_bytes()
    return name, b""


def load(raw, first, count):
    a = np.asarray(parse(raw, first, count), dtype=np.int32)
    net, win, loss, cost, high, kong, check_pay, show, birds, multi = a[:, 2:12].T
    outcome = net - show - birds
    if not (
        np.isin([win, loss, high, multi], [0, 1]).all()
        and not (kong.any() or check_pay.any())
        and np.all((high <= win) & (win + loss <= 1))
        and np.all((cost > 0) == (loss == 1))
        and np.all((outcome > 0) == (win == 1))
        and np.all(outcome[loss == 1] < 0)
    ):
        raise ValueError("cs-v2 ledger")
    return a


def score(binary, folder, first, count, lineup, names):
    start = monotonic()
    folder.mkdir(parents=True, exist_ok=False)
    settings = {n: policy(n) for n in names}
    lock = {
        "started": datetime.datetime.now().astimezone().isoformat(),
        "rule": "cs-v2",
        "binary": digest(binary),
        "first": first,
        "count": count,
        "seats": 4,
        "lineup": lineup,
        "columns": COLUMNS,
        "workers": 8,
        "seconds": 3600,
        "models": {
            n: [mode, data.decode().split()] for n, (mode, data) in settings.items()
        },
        "plan": digest(EVIDENCE / "plan.md"),
    }
    save(folder / "freeze.json", lock)

    def batch(job):
        name, wall = job
        mode, weights = settings[name]
        n = min(first + count - wall, 128)
        raw = subprocess.check_output(
            [binary, "cs-v2", str(wall), str(n), mode, lineup],
            input=weights,
            timeout=check(folder, start),
        )
        load(raw, wall, n)
        return raw

    result = {}
    with ThreadPoolExecutor(8) as pool:
        jobs = [(name, w) for name in names for w in range(first, first + count, 128)]
        batches = iter(pool.map(batch, jobs))
        for name in names:
            parts = []
            for k, _ in enumerate(range(first, first + count, 128), 1):
                parts.append(next(batches))
                if k % 64 == 0:
                    print(
                        lineup,
                        name,
                        "walls",
                        128 * k,
                        round(monotonic() - start, 2),
                        flush=True,
                    )
            raw = b"".join(parts)
            a = load(raw, first, count)
            path = folder / (name + ".tsv.gz")
            path.write_bytes(gzip.compress(raw, compresslevel=6, mtime=0))
            result[name] = {
                "mean": dict(zip(COLUMNS[2:12], a[:, 2:12].mean(0).tolist())),
                "peak_us": a[:, -2:].max(0).tolist(),
                "sha256": digest(path),
            }
            print(name, result[name], round(monotonic() - start, 2), flush=True)
    check(folder, start)
    if digest(binary) != lock["binary"]:
        raise RuntimeError("binary changed")
    save(folder / "scores.json", {"results": result, "seconds": monotonic() - start})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("build", type=Path)
    args = parser.parse_args()
    score(
        args.build / "regional_score",
        args.build / "baseline",
        189010000,
        4096,
        "base",
        BASELINES,
    )
