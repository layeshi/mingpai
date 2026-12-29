"""Opt-in V21 observation stream. Fixed 5 fps by default, causal burst mode on request."""

import argparse
import json
import sys
from pathlib import Path

import cv2

from dual_reader import layout
from moving import Moving
from observe import observe
from public_observer import PublicObserver
from v19 import VisionReader, sample


def run(path, stream, adaptive=False):
    if adaptive:
        from adaptive_sample import sample as dynamic

        images = dynamic(path)
    else:
        images = sample(path, fps=5)
    reader, areas, grip = VisionReader(), layout(), Moving()
    tracker, prev = PublicObserver(), None
    try:
        for index, ms, image in images:
            prev, row = observe(reader, areas, prev, image, ms, index, grip)
            result = tracker.step(row, image, reader)
            print(
                json.dumps(result, allow_nan=False, separators=(",", ":")), file=stream
            )
    finally:
        reader.worker.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument(
        "--adaptive", action="store_true", help="按运动与遮挡增加取帧，需高帧率原片"
    )
    parser.add_argument("-o", "--output", type=Path)
    a = parser.parse_args()
    if a.output and a.video.resolve() == a.output.resolve():
        parser.error("输出文件不能覆盖输入录像")
    cv2.setNumThreads(2)
    if a.output:
        with a.output.open("w") as stream:
            run(a.video, stream, a.adaptive)
    else:
        run(a.video, sys.stdout, a.adaptive)
