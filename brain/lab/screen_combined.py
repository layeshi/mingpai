"""Run new grouped screens, checking evaluator equivalence before each experiment."""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from screen_fast import policy
from select_b15 import select
from train_regional import Experiment, save
from tune_b15 import Sweep


def evaluate(binary, folder, rule, first, walls, items, workers=8):
    if not 1 <= workers <= 8:
        raise ValueError("worker count")
    run = Sweep(binary, folder, workers=workers)
    run.run(rule, first - 32, 24, items, "parity", compare=True)
    print("verified", len(items) * 96, flush=True)
    print(run.run(rule, first, walls, items, "comparison"), flush=True)
    control = Experiment(binary, folder / "reference")
    control.start = run.start
    with ThreadPoolExecutor(workers) as pool:
        ref = control.compare(
            pool, rule, first, walls, [("B13", []), ("B14", [])], archive=True
        )
    save(folder / "reference.json", ref)
    print(ref, flush=True)


def combos(root):
    candidates = select(root / "tune-cs", "cs")
    items = [policy(501)]
    for base in candidates:
        w = base.copy()
        w[23] = 821 + (w[23] - 201) * 10
        items.append(w)
    for i in [1, 4]:
        w = items[i + 1].copy()
        w[1] -= 25
        w[11] += 30
        w[12] += 40
        items.append(w)
    return items


if __name__ == "__main__":
    root = Path("build/b15")
    evaluate(Path(sys.argv[1]), root / "combined", "cs", 181230000, 2048, combos(root))
