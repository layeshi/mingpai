"""Learn policy mixtures on complete hands. The tests use new development walls."""

import json
import sys
from pathlib import Path
import time

import numpy as np
from screen_combined import evaluate
from screen_preference import arms
from screen_experts import mix
from screen_fast import policy
from tune_b15 import Sweep
from train_regional import save


def setup(rule):
    if rule == "sc":
        anchor = arms("sc")[1][:5] + [4300, 100] + [0] * 17
        base = anchor[:5] + [
            4300,
            65,
            25,
            12,
            0,
            12,
            0,
            10,
            0,
            5,
            0,
            0,
            0,
            5,
            15,
            10,
            25,
            10,
            15,
        ]
        spread = [0] * 6 + [
            25,
            24,
            18,
            15,
            16,
            11,
            15,
            12,
            15,
            10,
            12,
            10,
            25,
            45,
            62,
            55,
            30,
            33,
        ]
        return anchor, base, spread, 180490000, 3072, 10, 184
    anchor = mix(1)
    base = policy(441)
    base[1:9] = [55, 5, 20, 20, 60, 20, 5, 0]
    base[15:19] = [8, 45, 95, 4]
    spread = [
        0,
        26,
        18,
        24,
        40,
        110,
        95,
        33,
        100,
        25,
        0,
        24,
        18,
        13,
        9,
        23,
        45,
        130,
        20,
        60,
        5,
        6,
        28,
        0,
    ]
    return anchor, base, spread, 181310000, 1536, 8, 185


def score(rule, rows, without=None):
    n, w, d, cost, h = rows[:, :5].T
    if rule == "sc":
        # Seek fewer payments while restoring high-value wins.
        u = n + 0.6 * w - 3.4 * d - 0.15 * cost + 1.45 * h
        u -= 4.5 * np.maximum(0, d - d[0] + 0.007)
        u -= 3.5 * np.maximum(0, h[0] + 0.005 - h)
        u -= 2.8 * np.maximum(0, w[0] - 0.005 - w)
        u -= 0.35 * np.maximum(0, cost - cost[0])
    else:
        u = 0.4 * n + 0.9 * without + w - 3 * d - 0.15 * cost + 2.3 * h
        u -= 3 * np.maximum(0, w[0] - w)
        u -= 4 * np.maximum(0, d - d[0] + 0.006)
        u -= 4 * np.maximum(0, h[0] + 0.002 - h)
    return u


def train(binary, folder, rule, config=setup, objective=score, previous=None, workers=8):
    anchor, initial, spread, first, walls, epochs, seed = config(rule)
    center = np.asarray(initial, dtype=float)
    width = np.asarray(spread, dtype=float)
    assert len(width) == len(center) == 24
    rng = np.random.default_rng(seed)
    if not 1 <= workers <= 8:
        raise ValueError("worker count")
    run = Sweep(binary, folder,workers=workers)
    for i in range(epochs):
        z = rng.normal(size=(6, 24))
        candidates = center + np.vstack([z, -z]) * width
        items = [
            anchor,
            np.rint(center).astype(int).tolist(),
            *np.rint(candidates).astype(int).tolist(),
        ]
        if i == 0 and rule == "sc":
            run.run(
                rule,
                first - 72,
                24,
                [previous if previous is not None else arms("sc")[1], anchor],
                "baseline",
                compare=True,
                identical=(0, 1),
            )
        if i == 0:
            run.run(rule, first - 32, 24, items, "parity", compare=True)
        rows = run.run(rule, first + walls * i, walls, items, f"batch-{i}")
        rewards = objective(rule, rows, getattr(run, "without_bonus", None))
        elite = np.argsort(rewards[1:])[-4:] + 1
        sel = np.asarray(items)[elite]
        center = 0.50 * center + 0.50 * sel.mean(0)
        width = np.maximum(0.62 * width + 0.38 * sel.std(0), 0.23 * np.asarray(spread))
        record = dict(
            seed=seed,
            round=i,
            center=center.tolist(),
            width=width.tolist(),
            reward=rewards.tolist(),
            elite=elite.tolist(),
            seconds=time.monotonic() - run.start,
        )
        save(folder / f"update-{i}.json", record)
        print(
            i,
            rows[0, :5].round(5),
            rows[elite[-1], :5].round(5),
            round(record["seconds"], 1),
            flush=True,
        )


def select(folder, rule, config=setup, objective=score):
    anchor, _, _, _, _, rounds, _ = config(rule)
    centers = []
    winners = []
    for i in range(rounds):
        data = json.loads((folder / f"batch-{i}.json").read_text())
        update = json.loads((folder / f"update-{i}.json").read_text())
        val = objective(
            rule,
            np.array(data["rows"]),
            np.array(data.get("net_without_birds_show", [])),
        )
        if not np.allclose(val, update["reward"]):
            raise ValueError(i)
        best = update["elite"][-1]
        centers.append(np.rint(update["center"]).astype(int).tolist())
        winners.append((val[best] - val[0], data["items"][best]))
    return [
        anchor,
        centers[-1],
        centers[rounds // 2],
        *[w for _, w in sorted(winners, reverse=True)[:2]],
    ]


if __name__ == "__main__":
    binary = Path(sys.argv[1])
    root = Path("build/b15")
    rule = sys.argv[2]
    folder = root / ("blend-" + rule)
    if len(sys.argv) == 3:
        train(binary, folder, rule)
    else:
        first, count = (180530000, 16384) if rule == "sc" else (181330000, 6144)
        evaluate(
            binary,
            root / ("blend-test-" + rule),
            rule,
            first,
            count,
            select(folder, rule),
        )
