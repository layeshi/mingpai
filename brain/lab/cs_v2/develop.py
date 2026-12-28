"""Select an exported cs-v2 model on development walls before testing."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
from evaluate import EVIDENCE, digest, load, policy, save
from tune_b15 import Sweep

HERE = Path(__file__).resolve().parent


def arm(
    flags,
    win=150,
    high=180,
    loss=400,
    cost=40,
    prior=6,
    discard=30,
    call=24,
    ron=18,
    kong=20,
    sea=0,
):
    return (
        [flags, win, high, loss, cost, prior, discard, call, ron, kong, sea]
        + [0] * 12
        + [902]
    )


# Bits: discard, response, small ron, kong, sea. Zero is the 762 control.
TRIALS = [
    arm(0),
    arm(24),
    arm(28),
    arm(30),
    arm(31),
    arm(31, 80, 100, 300, 20, 3, 50, 45, 35, 40),
    arm(31, 160, 240, 500, 60, 8, 15, 12, 25, 25),
    arm(31, 70, 110, 280, 35, 5, 24, 24, 15, 10),
    arm(25),
    arm(26),
    arm(28, 40, 100, 200, 20, 3, ron=35, kong=45),
    arm(30, 180, 240, 500, 60, 6, call=55, ron=40, kong=60),
]


def header(weights):
    return "constexpr Balance selected{" + ", ".join(map(str, weights)) + "};\n"


def prepare(root):
    folder = root / "network"
    fit = json.loads((folder / "fit.json").read_text())
    model = folder / "csGold.inc"
    if not (
        fit["rule"] == "cs-v2" and digest(model) == fit["model"] and fit["epochs"] == 16
    ):
        raise ValueError("training output mismatch")
    shutil.copyfile(model, HERE / model.name)
    (HERE / "selected.inc").write_text(header(TRIALS[4]))


def develop(root, build):
    binary = build / "regional_score"
    folder = root / "network"
    if digest(HERE / "csGold.inc") != digest(folder / "csGold.inc"):
        raise ValueError("unexpected weights")
    parity = subprocess.check_output(
        [build / "cs_v2_test", folder / "parity.raw"], text=True
    )
    print(parity, flush=True)
    screen = Sweep(binary, root / "screen")
    first = 189099000
    screen.run("cs", first, 16, TRIALS, "parity", compare=True)
    raw = subprocess.check_output(
        [binary, "cs-v2", str(first), "16", "balance", "base"], input=policy("762")[1]
    )
    control = screen.call("cs", first, 16, [TRIALS[0]], single=True)[0]
    if not np.array_equal(load(raw, first, 16)[:, :-2], control[:, :-2]):
        raise ValueError("control does not replay 762")
    print("control and grouped parity OK", flush=True)
    stats = screen.run("cs", 189100000, 4096, TRIALS, "comparison")
    print("screen", stats[:, :5], flush=True)
    order = sorted(range(1, len(TRIALS)), key=lambda k: -stats[k, 0])
    indices = [0] + order[:2] + [1 if 1 not in order[:2] else order[2]]
    finalists = [TRIALS[i] for i in indices]
    save(
        root / "shortlist.json",
        {
            "indices": indices,
            "trials": finalists,
            "screen": digest(root / "screen/comparison.json"),
        },
    )
    confirm = Sweep(binary, root / "confirm")
    stats = confirm.run("cs", 189120000, 16384, finalists, "comparison")
    print("confirm", indices, stats[:, :5], flush=True)
    best = int(np.argmax(stats[1:, 0])) + 1
    weights = finalists[best]
    (HERE / "selected.inc").write_text(header(weights))
    save(
        root / "selection.json",
        {
            "rule": "cs-v2",
            "policy": "CS2",
            "model": digest(folder / "csGold.inc"),
            "parameters": digest(HERE / "selected.inc"),
            "confirmation": digest(root / "confirm/comparison.json"),
            "shortlist": digest(root / "shortlist.json"),
            "plan": digest(EVIDENCE / "plan.md"),
            "checks": parity.splitlines(),
            "index": best,
            "trial": indices[best],
            "weights": weights,
        },
    )
    print("selected", indices[best], weights, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--build", type=Path)
    args = parser.parse_args()
    if args.build:
        develop(args.root, args.build)
    else:
        prepare(args.root)
