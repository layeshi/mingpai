"""Recheck the paired cs-v2 roster comparison without touching model selection."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from evaluate import EVIDENCE, digest, save

FOLDER = EVIDENCE / "defaults"
METRICS = ["net", "win", "deal_in", "cost", "high"]


def summarize(folder, binary):
    plan = json.loads((folder / "freeze.json").read_text())
    path = folder / "games.tsv.gz"
    data = np.loadtxt(path, dtype=np.int64)
    if not (
        plan["source"] == digest(Path(__file__).with_suffix(".cpp"))
        and plan["plan"] == digest(folder / "plan.md")
        and plan["selection"] == digest(EVIDENCE / "selection.json")
        and plan["rule"] == "cs-v2"
        and plan["opponents"] == ["B10", "base", "B11"]
        and plan["models"] == ["B11", "CS2"]
        and plan["first"] == 212000000
        and plan["walls"] == 4096
        and data.shape == (32768, 12)
        and np.array_equal(data[:, 0], np.repeat(np.arange(212000000, 212004096), 8))
        and np.array_equal(data[:, 1], np.arange(len(data)) // 2 % 4)
        and np.array_equal(data[:, 2], np.arange(len(data)) % 2)
        and np.isin(data[:, [4, 5, 7]], [0, 1]).all()
        and np.all(data[:, 4] + data[:, 5] <= 1)
        and np.all(data[:, 7] <= data[:, 4])
        and np.array_equal(data[:, 5], data[:, 6] > 0)
        and np.all(data[:, 9] + data[:, 10] <= data[:, 8])
        and np.all(data[:, 6:] >= 0)
        and data[:, -1].max() < 500000
    ):
        raise ValueError("Invalid cs-v2 roster comparison")
    if binary:
        raw = subprocess.check_output([binary, str(plan["first"]), "8"], timeout=60)
        if not np.array_equal(
            np.loadtxt(raw.splitlines(), dtype=np.int64)[:, :-1], data[:64, :-1]
        ):
            raise ValueError("Replay mismatch")
    wall = data[:, 3:8].reshape(4096, 4, 2, 5).mean(1)
    diff = wall[:, 1] - wall[:, 0]
    rng = np.random.default_rng(17321)
    samples = np.vstack(
        [diff[rng.integers(4096, size=(20, 4096))].mean(1) for _ in range(100)]
    )
    result = {
        "games_sha256": digest(path),
        "metrics": METRICS,
        "walls": 4096,
        "games_each": 16384,
        "delta": diff.mean(0).tolist(),
        "ci95": np.percentile(samples, [2.5, 97.5], axis=0).T.tolist(),
    }
    for index, model in enumerate(plan["models"]):
        a = data[index::2]
        result[model] = {
            "mean": a[:, 3:8].mean(0).tolist(),
            "by_seat_net": a[:, 3].reshape(-1, 4).mean(0).tolist(),
            "choices": int(a[:, 8].sum()),
            "generic_cs2_reason": int(a[:, 9].sum()),
            "shanten_in_reason": int(a[:, 10].sum()),
            "peak_choice_us": int(a[:, 11].max()),
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path)
    args = parser.parse_args()
    result = summarize(FOLDER, args.binary)
    summary = FOLDER / "summary.json"
    if not summary.exists():
        save(summary, result)
    elif result != json.loads(summary.read_text()):
        raise ValueError("Archive mismatch")
    print(result)
