"""Disentangle the new Sichuan exchange/declaration from subsequent decisions."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from train_regional import WORKERS, Experiment, save

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    weights = json.loads(args.weights.read_text())["sc"]
    first, count = 42004000, 2048
    run = Experiment(args.binary, args.out)
    cases = [("B11", []), ("opening", weights), ("later", weights), ("train", weights)]
    save(
        run.out / "plan.json", dict(run.manifest, first=first, count=count, cases=cases)
    )
    try:
        with ThreadPoolExecutor(WORKERS) as pool:
            results = run.compare(pool, "sc", first, count, cases, archive=True)
        save(
            run.out / "summary.json",
            {"results": results, "elapsed_s": time.monotonic() - run.start},
        )
        print([(r["mode"], r["net"]) for r in results])
    except BaseException as exc:
        save(
            run.out / "failure.json",
            {"error": repr(exc), "elapsed_s": time.monotonic() - run.start},
        )
        raise
