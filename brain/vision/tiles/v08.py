"""V08. Causal event checks and observation-only state for the V07 pixel front end."""

import argparse
import json
import sys
from pathlib import Path

import cv2
from action_memory import Inventory
from dual_reader import DualReader, layout
from flow import Flow
from handoff import Handoff
from landings import Landings
from observe import observations
from tracking import snapshot


class Observer:
    def __init__(self):
        self.tracker = Flow()
        self.inventory = Inventory()
        self.gate = Landings()
        self.handoff = Handoff()

    def step(self, row):
        return self.update(row, self.tracker.step(row))

    def update(self, raw, row):
        if row.get("duplicate"):
            return dict(row, reviews=[])
        if row["reset"]:
            self.gate = Landings()
            self.handoff = Handoff()
        self.handoff.step(row, raw["motion"])
        self.gate.step(raw, row)
        row["groups"] = snapshot(row["tiles"])
        row["memory"] = self.inventory.step(row)
        return row


def run(path, fp, interval=1):
    observer = Observer()
    for row in observations(path, interval, DualReader(), layout()):
        print(
            json.dumps(observer.step(row), separators=(",", ":"), allow_nan=False),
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
