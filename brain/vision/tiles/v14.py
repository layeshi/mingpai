"""V14. Separate pending departures from confirmed, durable river positions."""

import argparse
import json
import sys
from pathlib import Path

import cv2
from dual_reader import DualReader, layout
from landing_review import LandingFlow, LandingReview
from moving import Moving
from observe import observe
from predict import frames
from river_stay import RiverInventory
from v13 import Observer as Prior


class Observer(Prior):
    def reset(self):
        super().reset()
        if not isinstance(self.tracker, LandingFlow):
            self.tracker = LandingFlow()
        self.inventory = RiverInventory()
        self.delivery = LandingReview()
        self.tracker.review = self.delivery

    def finish(self, row, hints, image=None, reader=None):
        self.delivery.align(row, self.gate.links)
        return super().finish(row, hints, image, reader)


def run(path, fp, interval=1):
    observer = Observer()
    reader = DualReader()
    areas = layout()
    grip = Moving()
    preview = None
    for f, ms, image in frames(path, interval, 0):
        preview, row = observe(reader, areas, preview, image, ms, f, grip)
        print(
            json.dumps(
                observer.step(row, image, reader),
                separators=(",", ":"),
                allow_nan=False,
            ),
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
