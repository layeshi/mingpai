"""V11. Review contested river candidates and small exposed faces."""

import argparse
import json
import sys
from pathlib import Path

import cv2
from dual_reader import DualReader, layout
from meld_focus import scan
from moving import Moving
from observe import observe
from predict import frames
from settling import Settling
from v10 import Observer as Prior


class Observer(Prior):
    def reset(self):
        super().reset()
        self.gate = Settling()

    def step(self, raw, image=None, reader=None):
        links = self.gate.links
        if image is not None and reader is not None:
            links.scan = lambda p: scan(image, reader, p)
        try:
            return super().step(raw, image, reader)
        finally:
            links.scan = None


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
