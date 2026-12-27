"""V17. Recheck destination evidence before making a transfer."""

import argparse
import json
import sys
from pathlib import Path

import cv2
from dual_reader import DualReader, layout
from moving import Moving
from observe import observe
from predict import frames
from v16 import Observer as Prior
from verification import Verification


class Observer(Prior):
    def reset(self):
        super().reset()
        self.verification = Verification()
        self.last_verification = None

    def step(self, raw, image=None, reader=None):
        source = super().step(raw, image, reader)
        if source.get("duplicate"):
            return dict(
                self.last_verification,
                frame=source["frame"],
                reset=False,
                duplicate=True,
                changes=[],
                reviews=[],
                memory=dict(self.last_verification["memory"], updates=[]),
            )
        self.last_verification = self.verification.step(source)
        return self.last_verification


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
