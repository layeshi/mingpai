"""Summarize first deal-ins and payouts, using one rotating seat per wall."""

import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from train_regional import digest, save


def compare(binary, out, rule, first, count, params):
    assert 180000000 <= first and first + count <= 200000000 and count % 250 == 0
    fields = [
        "seed",
        "net",
        "win",
        "high",
        "first_loss",
        "paid",
        "declined",
        "peng",
        "chi",
        "gang",
        "drawn",
        "received",
        "self_loss",
        "earned",
        "spent",
        "check",
        "pure",
        "triplet",
        "seven",
    ]
    result = {
        "rule": rule,
        "first": first,
        "count": count,
        "weights": params,
        "binary": digest(binary),
    }
    start = time.monotonic()
    for policy in ("B14", "balance"):

        def job(i, mode=policy):
            if (out.parent / "stop").exists():
                raise RuntimeError("stopped")
            p = subprocess.check_output(
                [binary, rule, str(first + i * 250), "250", mode],
                input=" ".join(map(str, params + [0] * (24 - len(params)))).encode(),
                timeout=start + 3600 - time.monotonic(),
            )
            return np.fromstring(p, sep=" ").reshape(-1, len(fields))

        with ThreadPoolExecutor(8) as pool:
            raw = np.concatenate(list(pool.map(job, range(count // 250))))
        result[policy] = summarize(raw, fields, first, count)
    result["seconds"] = time.monotonic() - start
    save(out, result)


def summarize(raw, fields, first, count):
    if not np.array_equal(raw[:, 0], np.arange(first, first + count)):
        raise ValueError("seed mismatch")
    metrics = {
        k: float(a.mean())
        for k, a in zip(fields, raw.T)
        if k not in ("seed", "first_loss")
    }
    metrics["losses"] = dict(
        zip(
            [
                "none",
                "only_lack",
                "choose_lack",
                "claim",
                "only_other",
                "discard",
                "kong",
            ],
            (np.bincount(raw[:, 4].astype(int) + 1, minlength=7) / count).tolist(),
        )
    )
    return metrics


if __name__ == "__main__":
    binary, folder = sys.argv[1:]
    for rule, seed, n, p in [
        ("sc", 180070000, 24000, "pairs5"),
        ("cs", 181010000, 12000, "cs1"),
    ]:
        info = json.loads((Path(folder) / (p + ".json")).read_text())
        compare(
            Path(binary),
            Path(folder) / (rule + "-audit.json"),
            rule,
            seed,
            n,
            info["items"][1 if rule == "sc" else 3],
        )
