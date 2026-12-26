"""V09 video observer with auditable hand and public area updates."""

import argparse
import json
import sys
from pathlib import Path

import cv2
from dual_reader import DualReader, layout
from flow import Flow
from handoff import Handoff
from landings import Landings
from meld_focus import Focus
from melds import ClaimInventory, MeldVotes
from moving import Moving
from observe import observe
from predict import frames
from tracking import snapshot


class HandOnly(Handoff):
    def _draw(self, row, transform):
        # V08 diagnostic could not distinguish neighbouring wall backs.
        # Preserve raw IDs instead of guessing a draw source.
        pass


class Observer:
    def __init__(self):
        self.tracker = Flow()
        self.reset()

    def reset(self):
        self.handoff = HandOnly()
        self.gate = Landings()
        self.votes = MeldVotes()
        self.inventory = ClaimInventory()
        self.focus = Focus()

    def step(self, raw, image=None, reader=None):
        row = self.tracker.step(raw)
        if row.get("duplicate"):
            return dict(row, reviews=[], memory=dict(row["memory"], updates=[]))
        if row["reset"]:
            self.reset()
        self.handoff.step(row, raw["motion"])
        self.gate.step(raw, row)
        by_quad = {
            tuple(map(tuple, t["quad"])): t["hint"] for t in raw["tiles"] if "hint" in t
        }
        hints = {
            t["id"]: by_quad.get(tuple(map(tuple, t["quad"])))
            for t in row["tiles"]
            if t["zone"] == "meld"
        }
        return self.finish(row, hints, image, reader)

    def finish(self, row, hints, image=None, reader=None):
        self.votes.step(row, hints)
        if image is not None:
            self.focus.step(row, image, reader)
        row["groups"] = snapshot(row["tiles"])
        row["memory"] = self.inventory.step(row)
        self.focus.remember(row["memory"]["updates"])
        return row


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
