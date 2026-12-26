"""V12. Observe and retain verified exposed packs across occlusions."""

import argparse
import json
import sys
from pathlib import Path

import cv2
from claim_landings import ClaimLandings
from distant import Distant
from dual_reader import DualReader, layout
from meld_strip import StripSearch
from moving import Moving
from observe import observe
from packs import PackInventory
from predict import frames
from tracking import snapshot
from v11 import Observer as Prior


class Observer(Prior):
    def reset(self):
        super().reset()
        self.gate = ClaimLandings()
        self.inventory = PackInventory()
        self.reread = Distant()
        self.strips = StripSearch()

    def finish(self, row, hints, image=None, reader=None):
        for t in row["tiles"]:
            if t.get("link_reason") in ("slot_swap", "river_gap"):
                self.votes.votes.pop(t["id"], None)
                self.votes.votes.pop(t["old_id"], None)
        self.votes.step(row, hints)
        if image is not None:
            self.focus.step(row, image, reader)
            self.reread.step(row, image)
            self.strips.step(row, image, reader, self.reread, self.inventory)
        row["groups"] = snapshot(row["tiles"])
        row["memory"] = self.inventory.step(row)
        updates = row["memory"]["updates"]
        self.focus.remember(updates)
        self.gate.remember(updates)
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
