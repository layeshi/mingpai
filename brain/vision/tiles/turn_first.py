"""Restore the first V18.2 book and protocol in a temporary source tree."""

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from blind import digest

HOME = Path(__file__).resolve().parent
ROOT = HOME.parents[2]
STUDY = ROOT / "brain/evidence/vision-turn-order"


def original(batch, root, out):
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        module = work / "brain/vision/tiles"
        shutil.copytree(HOME, module, ignore=shutil.ignore_patterns("__pycache__"))
        subprocess.run(
            [
                "git",
                "apply",
                "--no-index",
                "--whitespace=nowarn",
                STUDY / "first.patch",
            ],
            check=True,
            cwd=work,
        )
        for rel in (
            ".scratch",
            "build",
            "brain/evidence",
            "brain/virtual",
            "brain/arena",
            "brain/lab",
            "brain/include",
            "brain/src",
            "brain/vendor",
        ):
            (work / rel).symlink_to(ROOT / rel, target_is_directory=True)
        for line in (STUDY / "frozen.sha256").read_text().splitlines():
            if digest(work / line[66:]) != line[:64]:
                raise ValueError("首轮校验不符 " + line[66:])
        args = (
            [module / "turn_blind.py", "score", root.resolve(), "--out", out.resolve()]
            if batch == "new"
            else [module / "turn_score.py", batch, out.resolve()]
        )
        subprocess.run([sys.executable, "-B", *args], cwd=work, check=True)
        for f in ("games.json", "results.json", "plays.csv"):
            if digest(out / f) != digest(STUDY / batch / f):
                raise ValueError("首轮报告不符 " + f)
        print("V18.2 首轮复算一致", batch)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("batch", choices=["history", "known", "independent", "new"])
    p.add_argument("out", type=Path)
    p.add_argument("--root", type=Path, default=ROOT / "build/v182/validation")
    original(**vars(p.parse_args()))
