"""Find Sichuan attack weights around the defensive policy trained on 117000000."""

import json
import sys
import time
from pathlib import Path

import numpy as np
from screen_combined import evaluate
from screen_policy import case
from train_regional import save
from tune_b15 import Sweep


def score(rows):
    net, win, loss, cost, high = rows[:, :5].T
    utility = net + win - 3.9 * loss - 0.18 * cost + 1.7 * high
    # Three development screens put teacher loss at 32.23%, high at 25.62%.
    # Target margins on the same walls instead of tracking wall-to-wall drift.
    utility -= np.maximum(0, loss - loss[0] + 0.006) * 3
    utility -= np.maximum(0, win[0] - win - 0.004) * 2
    utility -= np.maximum(0, high[0] - high - 0.002) * 3
    utility -= np.maximum(0, cost - cost[0]) * 0.4
    return utility


def tune(root, binary):
    runner = Sweep(binary, root / "tune-policy")
    rng = np.random.default_rng(177)
    center = np.asarray(case(2, 55, 350, 355, 40, 10, 10), dtype=float)
    center[13:16] = [34, 25, 0]
    sigma = np.zeros(24)
    sigma[8:23] = [42, 95, 105, 28, 0, 27, 27, 20, 50, 58, 50, 12, 27, 12, 16]
    width = sigma.copy()
    for ep in range(8):
        noise = rng.normal(size=(6, 24))
        peers = center + np.vstack((noise, -noise)) * width
        peers[:, 22] = np.clip(peers[:, 22], 20, 105)
        peers[:, 5] = rng.choice([4001, 4002, 4003], size=len(peers))
        items = [
            case(1, 0),
            np.rint(center).astype(int).tolist(),
            *np.rint(peers).astype(int).tolist(),
        ]
        if not ep:
            runner.run("sc", 180359968, 24, items, "parity", compare=True)
        rows = runner.run("sc", 180360000 + 2048 * ep, 2048, items, f"batch-{ep}")
        reward = score(rows)
        elite = np.argsort(reward[1:])[-4:] + 1
        best = np.asarray(items)[elite]
        center = 0.45 * center + 0.55 * best.mean(0)
        center[5] = 4001 + np.bincount(best[:, 5] - 4001, minlength=3).argmax()
        width = np.maximum(0.60 * width + 0.4 * best.std(0), sigma * 0.22)
        width[sigma == 0] = 0
        info = dict(
            seed=177,
            step=ep,
            center=center.tolist(),
            width=width.tolist(),
            score=reward.tolist(),
            elite=elite.tolist(),
            seconds=time.monotonic() - runner.start,
        )
        save(runner.folder / f"update-{ep}.json", info)
        print(
            ep,
            rows[0, :5].round(5),
            rows[elite[-1], :5].round(5),
            round(info["seconds"], 1),
            flush=True,
        )


def candidates(folder):
    centers = []
    winners = []
    for ep in range(8):
        update = json.loads((folder / f"update-{ep}.json").read_text())
        batch = json.loads((folder / f"batch-{ep}.json").read_text())
        reward = score(np.asarray(batch["rows"]))
        i = update["elite"][-1]
        if not np.allclose(reward, update["score"]):
            raise ValueError(ep)
        winners.append((reward[i] - reward[0], batch["items"][i]))
        centers.append(np.rint(update["center"]).astype(int).tolist())
    return [
        case(1, 0),
        centers[-1],
        centers[4],
        *[w for _, w in sorted(winners, reverse=True)[:2]],
    ]


if __name__ == "__main__":
    root = Path("build/b15")
    binary = Path(sys.argv[1])
    if len(sys.argv) == 2:
        tune(root, binary)
    else:
        evaluate(
            binary,
            root / "finalists-policy",
            "sc",
            180390000,
            12288,
            candidates(root / "tune-policy"),
        )
