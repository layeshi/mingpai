"""Reproduce the first V18 study in a disposable tree without changing the viewer."""

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from blind import digest

TILES = Path(__file__).resolve().parent
ROOT = TILES.parents[2]
ARCHIVE = ROOT / "brain/evidence/vision-replay/blind"


def original(root, out, history):
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        module = work / "brain/vision/tiles"
        shutil.copytree(TILES, module, ignore=shutil.ignore_patterns("__pycache__"))
        subprocess.run(
            [
                "git",
                "apply",
                "--no-index",
                "--whitespace=nowarn",
                ARCHIVE / "original.patch",
            ],
            cwd=work,
            check=True,
        )
        for rel in (
            ".scratch",
            "build",
            "brain/lab",
            "brain/arena",
            "brain/virtual",
            "brain/src",
            "brain/include",
            "brain/vendor",
        ):
            (work / rel).symlink_to(ROOT / rel, target_is_directory=True)
        base = work / "brain/evidence"
        study = base / "vision-replay"
        study.mkdir(parents=True)
        for path in ARCHIVE.parent.parent.iterdir():
            if path != ARCHIVE.parent:
                (base / path.name).symlink_to(path)
        for name in ("selection.json", "pilot-walls.json"):
            (study / name).symlink_to(ARCHIVE.parent / name)
        for name in ("frozen.sha256", "scoring.sha256"):
            (study / name).symlink_to(ARCHIVE / name)
            for line in (ARCHIVE / name).read_text().splitlines():
                if digest(work / line[66:]) != line[:64]:
                    raise ValueError("初版校验不符 " + line[66:])
        subprocess.run(
            [
                sys.executable,
                "-B",
                module / "replay_score.py",
                root.resolve(),
                out.resolve(),
                *(["--history"] if history else []),
            ],
            cwd=work,
            check=True,
        )
        baseline = ARCHIVE.parent / "history" if history else ARCHIVE
        for name in ("results.json", "games.json", "plays.csv"):
            if digest(baseline / name) != digest(out / name):
                raise ValueError("首测复算与原报告不一致 " + name)
        print("首测复算一致", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--history", action="store_true")
    original(**vars(parser.parse_args()))
