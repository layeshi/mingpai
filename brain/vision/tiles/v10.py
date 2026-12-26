"""V10. Camera-based short landings and public tile identity."""

import argparse
import json
import sys
from pathlib import Path

import cv2
from continuity import Continuity
from dual_reader import DualReader, layout
from moving import Moving
from observe import observe
from predict import frames
from river import RiverGate
from v09 import Observer as ClaimObserver


class Observer(ClaimObserver):
    def reset(self):
        super().reset()
        self.gate = RiverGate()
        self.inventory = Continuity()

    def finish(self, row, hints, image=None, reader=None):
        for t in row["tiles"]:
            if t.get("link_reason") in ("slot_swap", "river_gap"):
                self.votes.votes.pop(t["id"], None)
                self.votes.votes.pop(t["old_id"], None)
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
