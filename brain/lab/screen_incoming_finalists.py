"""Replicate the first exchange improvement on larger, unseen development sets."""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from select_b15 import select
from train_regional import Experiment, save
from tune_b15 import Sweep

if __name__ == "__main__":
    root = Path("build/b15")
    binary = Path(sys.argv[1])
    first, count = 180300000, 8192
    items = select(root / "tune-sc", "sc")
    arms = []
    for i in [0, 1, 2]:
        for code in [100, 2080]:
            w = items[i].copy()
            w[0] = code
            arms.append(w)
    runner = Sweep(binary, root / "incoming-second")
    runner.run("sc", 180290000, 24, arms, "parity", compare=True)
    print(runner.run("sc", first, count, arms, "comparison"), flush=True)
    control = Experiment(binary, runner.folder / "reference")
    with ThreadPoolExecutor(8) as pool:
        ref = control.compare(
            pool, "sc", first, count, [("B13", []), ("B14", [])], archive=True
        )
    save(runner.folder / "reference.json", ref)
