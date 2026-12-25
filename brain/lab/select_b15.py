"""Advance the CEM center and two independent training finalists to a fresh screen."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from screen_cs_trade import style
from screen_endgame import option
from train_regional import Experiment, save
from tune_b15 import Sweep


def select(folder, rule):
    updates = sorted(
        folder.glob("update-*.json"), key=lambda p: int(p.stem.split("-")[1])
    )
    if len(updates) < 4:
        raise ValueError("unfinished selection")
    centers = []
    winners = []
    for i, path in enumerate(updates):
        data = json.loads(path.read_text())
        screen = json.loads((folder / f"{rule}-{i}.json").read_text())
        score = np.asarray(screen["rows"]) @ np.asarray(data["scale"])
        elite = (np.argsort(score[1:])[-4:] + 1).tolist()
        if elite != data["elite"]:
            raise ValueError("training ranking changed")
        centers.append(np.rint(data["center"]).astype(int).tolist())
        relative = score[elite[-1]] - score[0]
        winners.append((relative, screen["items"][elite[-1]]))
    candidates = [centers[-1], centers[len(centers) // 2]]
    for _, w in sorted(winners, reverse=True):
        if w not in candidates:
            candidates.append(w)
        if len(candidates) == 4:
            break
    if rule == "sc":
        return [option(11, 10, 30, 30, 50, 0, 25, 30, 5), *candidates]
    return [style(2, 0, 0, 0, amount=100), *candidates]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("rule", choices=["cs", "sc"])
    parser.add_argument("first", type=int)
    parser.add_argument("count", type=int)
    args = parser.parse_args()
    rule = args.rule
    items = select(args.folder / ("tune-" + rule), rule)
    screen = Sweep(args.binary, args.folder / ("finalists-" + rule))
    screen.test()
    rows = screen.run(rule, args.first, args.count, items, "comparison")
    print(rows, flush=True)
    control = Experiment(args.binary, screen.folder / "reference")
    with ThreadPoolExecutor(8) as pool:
        reference = control.compare(
            pool, rule, args.first, args.count, [("B13", []), ("B14", [])], archive=True
        )
    save(screen.folder / "reference.json", reference)
    print(reference, flush=True)
