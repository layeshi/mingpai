"""Run in a clean directory containing only the frozen runtime and clip.mp4."""

import gzip
import json
from pathlib import Path
import subprocess

import cv2

from public_observer import ENABLED, transforms
from v182 import run as old
from v19 import run as current


def seal(name, signals, script, branch):
    data = json.loads(subprocess.check_output(["node", script, branch], input=signals))[
        branch
    ]
    path = Path(name + ".json.gz")
    path.write_bytes(
        gzip.compress(
            json.dumps(data, allow_nan=False, separators=(",", ":")).encode(), mtime=0
        )
    )


def main():
    cv2.setNumThreads(2)
    movie = Path("clip.mp4")
    with Path("old.jsonl").open("w") as f:
        old(movie, f)
    seal("secondary", Path("old.jsonl").read_bytes(), "resume_stream.cjs", "baseline")
    with Path("raw.jsonl").open("w") as f:
        current(movie, f, fps=5)
    raw = Path("raw.jsonl").read_bytes()
    seal("control", raw, "public_stream.cjs", "control")
    stages = transforms(ENABLED)
    candidate = bytearray()
    for line in raw.splitlines():
        row = json.loads(line)
        for stage in stages:
            row = stage.step(row)
        candidate.extend(
            json.dumps(row, separators=(",", ":"), allow_nan=False).encode() + b"\n"
        )
    seal("candidate", bytes(candidate), "public_stream.cjs", "source")
    for name, payload in (
        ("control", raw),
        ("candidate", candidate),
        ("secondary", Path("old.jsonl").read_bytes()),
    ):
        Path(name + ".tracks.gz").write_bytes(
            gzip.compress(payload, compresslevel=3, mtime=0)
        )


if __name__ == "__main__":
    main()
