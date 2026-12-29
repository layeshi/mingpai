"""Isolated recognition process. The only recording in its directory is clip.mp4."""

import gzip
import json
import subprocess
from pathlib import Path

import cv2
from dual_reader import DualReader
from resume_hand import ResumeHand, local_read
from v19 import VisionReader
from v19 import run as run_new
from v20_replay import replay
from v182 import run as run_old


def write_file(name, data):
    raw = json.dumps(
        data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode()
    Path(name).write_bytes(gzip.compress(raw, compresslevel=3, mtime=0))


def recognize(version):
    movie = Path("clip.mp4")
    raw = Path(version + ".jsonl")
    with raw.open("x") as out:
        if version == "v183":
            run_old(movie, out)
        else:
            run_new(movie, out, fps=5)
    # The optional crop witness is inspected separately, so even a false hint
    # cannot change any automatic decision input or raw tracker state.
    reader = DualReader() if version == "v183" else VisionReader()
    cap = cv2.VideoCapture(str(movie))
    edge = ResumeHand()
    hints = []
    try:
        with raw.open() as src:
            for n, line in enumerate(src):
                row = json.loads(line)
                if row["frame"] != n or row["t_ms"] != n * 200 or not cap.grab():
                    raise ValueError("观测时间不连续")

                def crop(tile):
                    ok, img = cap.retrieve()
                    if not ok:
                        raise ValueError("复读失败")
                    return local_read(img, reader, tile)

                review = edge.step(row, crop)
                if review is not row:
                    hints.append(review["memory"]["turn"]["edgeHint"])
            if cap.grab():
                raise ValueError("观测不完整")
    finally:
        reader.worker.shutdown()
        cap.release()
    with raw.open("rb") as source:
        books = json.loads(
            subprocess.check_output(["node", "resume_stream.cjs"], stdin=source)
        )
    # Seal all rule branches before touching the offline smoother.
    write_file(version + ".books.gz", {"books": books, "hints": hints})
    with raw.open("rb") as source:
        write_file(
            version + ".estimates.gz", replay(json.loads(line) for line in source)
        )
    Path(version + ".tracks.gz").write_bytes(
        gzip.compress(raw.read_bytes(), compresslevel=3, mtime=0)
    )


if __name__ == "__main__":
    cv2.setNumThreads(3)
    for v in ("v183", "v19"):
        recognize(v)
