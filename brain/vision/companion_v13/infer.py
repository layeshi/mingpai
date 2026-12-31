"""Anonymous worker. Only input.mp4 and immutable code/models are staged in its working tree."""
import gzip
import json
from pathlib import Path
import resource
import sys

import cv2

from brain.vision.companion_viewer import source
from brain.vision.companion_viewer.presenter import Presenter


def run():
    video = Path("input.mp4")
    cv2.setNumThreads(2)
    backend = sys.argv[2]
    options = {}
    if backend != "opencv":
        frozen = Path(sys.argv[1])
        sys.path.insert(0, str(frozen / "build/companion/v13/bench-env"))
        from .benchmark import BACKENDS
        options = BACKENDS[backend]
    engine, stream = source.live_pipeline(video, **options)
    display = Presenter()
    rows, presented = [], []
    for row, _ in stream:
        rows.append(row)
        presented.append(display.step(row))
    data = dict(backend=backend, video_sha256=source.digest(video), rows=rows, presented=presented,
                live_turns=[t["live"] for t in engine.trace.values()],
                live_calls=engine.live_calls, heals=engine.hand.heals,
                peak_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss /
                (2**20 if sys.platform == "darwin" else 1024))
    with gzip.open("out.json.gz", "xt") as dst:
        json.dump(data, dst, allow_nan=False)


if __name__ == "__main__":
    run()
