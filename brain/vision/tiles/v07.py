"""V07 image-only inference with separate face/back locators and conservative reporting."""

import argparse
import json
import sys
from pathlib import Path

import cv2
from dual_reader import DualReader, layout
from flow import Flow
from observe import observations


def run(path, fp, interval=1):
    tracker = Flow()
    for row in observations(path, interval, DualReader(), layout()):
        print(
            json.dumps(tracker.step(row), separators=(",", ":"), allow_nan=False),
            file=fp,
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("--interval", type=int, default=1)
    p.add_argument("--output", "-o", type=Path)
    args = p.parse_args()
    cv2.setNumThreads(3)
    if args.output:
        with args.output.open("x") as fp:
            run(args.input, fp, args.interval)
    else:
        run(args.input, sys.stdout, args.interval)
