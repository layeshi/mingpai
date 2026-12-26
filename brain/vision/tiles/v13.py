"""V13. Reconcile evidence when an exposed set takes a discard."""

import argparse
import json
import sys
from pathlib import Path

import cv2
from dual_reader import DualReader, layout
from moves import MoveInventory
from moving import Moving
from observe import observe
from predict import frames
from river_review import RiverReview
from v12 import Observer as Prior


class Observer(Prior):
    def reset(self):
        super().reset()
        self.inventory = MoveInventory()
        self.delivery = RiverReview()

    def finish(self, row, hints, image=None, reader=None):
        self.delivery.step(row)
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
