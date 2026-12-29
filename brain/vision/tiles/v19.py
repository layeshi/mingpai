"""V19 lightweight visual candidate. Inputs are decoded pixels and timestamps only."""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from dual_reader import DualReader, layout
from moving import Moving
from observe import observe
from predict import WEIGHTS, frames
from v182 import Observer

MODELS = WEIGHTS / "v19"


class VisionReader(DualReader):
    """Keep the established back detector unless explicitly comparing the candidate."""

    def __init__(self, adapted=False, second=True):
        super().__init__(
            MODELS / "finder.onnx" if adapted else WEIGHTS / "v07/finder.onnx"
        )
        self.second = (
            cv2.dnn.readNetFromONNX(str(MODELS / "faces.onnx")) if second else None
        )

    def classify(self, crops):
        primary = super().classify(crops)
        if self.second is None:
            return primary
        from features import normalize

        x = normalize(crops)
        self.second.setInput(
            np.concatenate([np.rot90(x, i, axes=(2, 3)) for i in range(4)])
        )
        z = self.second.forward().reshape(4, len(x), -1).mean(0)
        other = np.exp(z - z.max(1, keepdims=True))
        other /= other.sum(1, keepdims=True)
        # Geometric pooling sharpens agreement. On disagreement average
        # both votes before applying the original confidence thresholds.
        agree = primary.argmax(1) == other.argmax(1)
        votes = np.sqrt(primary * other)
        votes /= np.maximum(1e-15, votes.sum(1, keepdims=True))
        return np.where(agree[:, None], votes, (primary + other) * 0.5)


def sample(path, fps=15):
    """No duplicated pictures when the input frame rate is lower than requested."""
    if not 1 <= fps <= 60:
        raise ValueError("采样率应在 1 至 60 之间")
    next_ms = 0
    index = 0
    for _, ms, image in frames(path, 1, 0):
        if ms + 0.01 < next_ms:
            continue
        yield index, ms, image
        index += 1
        next_ms = (int((ms + 0.01) * fps / 1000) + 1) * 1000 / fps


def run(path, stream, fps=15, reader=None):
    tracker, areas, grip = Observer(), layout(), Moving()
    reader = reader or VisionReader()
    prev = None
    try:
        for i, ms, img in sample(path, fps):
            prev, row = observe(reader, areas, prev, img, ms, i, grip)
            result = tracker.step(row, img, reader)
            print(
                json.dumps(result, separators=(",", ":"), allow_nan=False), file=stream
            )
    finally:
        reader.worker.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("-o", "--output", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(3)
    if args.output:
        with args.output.open("x") as out:
            run(args.input, out, args.fps)
    else:
        run(args.input, sys.stdout, args.fps)
