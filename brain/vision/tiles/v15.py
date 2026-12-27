"""V15. Cross-check transfers, repeated faces and obscured throws."""

import argparse
import json
import sys
from pathlib import Path

import cv2
from dual_reader import DualReader, layout
from moving import Moving
from observe import observe
from predict import frames
from reconcile import ReconciledInventory
from reconcile_review import ReconcileReview, recover_source
from v14 import Observer as Prior


class Observer(Prior):
    def reset(self):
        super().reset()
        self.inventory = ReconciledInventory()
        self.delivery = ReconcileReview()
        self.tracker.review = self.delivery

    def finish(self, row, hints, image=None, reader=None):
        recover_source(row, self.inventory.new_call)
        result = super().finish(row, hints, image, reader)
        for e in result["changes"]:
            if e.get("basis") in ("interrupted_read", "carried_copy", "claim_seat"):
                self.gate.pending.pop(e["id"], None)
                self.gate.questions.pop(e["id"], None)
                self.gate.emitted.add(e["id"])
                self.gate.last = e.copy()
                self.gate.recent_play = row["t_ms"]
        self.delivery.remember(result["memory"]["updates"])
        return result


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
