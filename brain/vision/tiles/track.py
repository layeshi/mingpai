"""Image/video observations with relative seats and clip-local physical track IDs."""

import argparse
import json
import sys
from pathlib import Path

import cv2
from observe import observations
from predict import Reader
from regions import Regions
from tracking import Tracker


def run(stream, fp):
    tracker = Tracker()
    for row in stream:
        result = tracker.step(row)
        print(
            json.dumps(result, separators=(",", ":"), allow_nan=False),
            file=fp,
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("--interval", type=int, default=1)
    p.add_argument("--output", "-o", type=Path)
    args = p.parse_args()
    cv2.setNumThreads(4)
    samples = observations(args.input, args.interval, Reader(), Regions())
    if args.output:
        with args.output.open("x") as fp:
            run(samples, fp)
    else:
        run(samples, sys.stdout)
