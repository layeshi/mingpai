"""Optimize full-game decisions around the 501 hand estimator, then retest on new walls."""

import json
import sys
import time
from pathlib import Path

import numpy as np
from screen_combined import evaluate
from screen_fast import policy
from tune_b15 import Sweep, save


def tune(binary, root):
    anchor = policy(501)
    run = Sweep(binary, root / "tune-fast")
    rng = np.random.default_rng(176)
    center = np.array(policy(701), dtype=float)
    center[[9, 10, 11, 12, 13, 14, 15, 16]] = [18, 42, 70, 75, 65, 275, 4, 2]
    scale = np.array(
        [
            0,
            9,
            30,
            100,
            32,
            32,
            35,
            7,
            16,
            15,
            50,
            40,
            110,
            55,
            130,
            4,
            4,
            4,
            4,
            6,
            35,
            35,
            4,
            0,
        ],
        dtype=float,
    )
    width = scale.copy()
    for step in range(10):
        noise = rng.normal(size=(6, 24))
        configs = center + np.vstack((noise, -noise)) * width
        items = [
            anchor,
            center.round().astype(int).tolist(),
            *configs.round().astype(int).tolist(),
        ]
        if step == 0:
            check = run.run(
                "cs",
                181239968,
                24,
                [anchor, policy(701), items[1], items[-1]],
                "parity",
                compare=True,
                identical=(0, 1),
            )
            if not np.array_equal(check[0], check[1]):
                raise ValueError("estimator mismatch")
        rows = run.run("cs", 181240000 + 1024 * step, 1024, items, f"batch-{step}")
        net, win, loss, cost, high = rows[:, :5].T
        score = (
            0.2 * net
            + 1.2 * run.without_bonus
            + 1.5 * win
            - 4 * loss
            - 0.25 * cost
            + 3.5 * high
        )
        score -= np.maximum(0, loss - loss[0] + 0.011) * 2.5
        score -= np.maximum(0, win[0] - win) * 2
        score -= np.maximum(0, high[0] - high) * 3
        elite = np.argsort(score[1:])[-4:] + 1
        chosen = np.asarray(items)[elite]
        center = 0.48 * center + 0.52 * chosen.mean(0)
        width = np.maximum(0.57 * width + 0.43 * chosen.std(0), 0.20 * scale)
        info = {
            "seed": 176,
            "step": step,
            "score": score.tolist(),
            "elite": elite.tolist(),
            "center": center.tolist(),
            "width": width.tolist(),
            "seconds": time.monotonic() - run.start,
        }
        save(run.folder / f"update-{step}.json", info)
        print(
            step,
            rows[0, :5].round(5),
            rows[elite[-1], :5].round(5),
            round(info["seconds"], 1),
            flush=True,
        )


def finalists(folder):
    winners = []
    centers = []
    for step in range(10):
        info = json.loads((folder / f"update-{step}.json").read_text())
        items = json.loads((folder / f"batch-{step}.json").read_text())["items"]
        centers.append(np.rint(info["center"]).astype(int).tolist())
        i = info["elite"][-1]
        winners.append((info["score"][i] - info["score"][0], items[i]))
    return [
        policy(501),
        centers[-1],
        centers[4],
        *[x[1] for x in sorted(winners, reverse=True)[:2]],
    ]


if __name__ == "__main__":
    root = Path("build/b15")
    binary = Path(sys.argv[1])
    if len(sys.argv) == 2:
        tune(binary, root)
    else:
        evaluate(
            binary,
            root / "finalists-fast",
            "cs",
            181260000,
            4096,
            finalists(root / "tune-fast"),
        )
