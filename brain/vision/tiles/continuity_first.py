"""Reproduce the original V18.3 evaluation from its untouched sealed inputs."""

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from blind import digest
from recovery_report import require

HOME = Path(__file__).resolve().parent
ROOT = HOME.parents[2]
STUDY = ROOT / "brain/evidence/vision-continuity"


def reproduce(cache):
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
            cwd=work,
            check=True,
        )
        for name in (
            ".scratch",
            "build",
            "src",
            "brain/evidence",
            "brain/arena",
            "brain/lab",
            "brain/src",
            "brain/vendor",
            "brain/virtual",
            "brain/include",
        ):
            (work / name).symlink_to(ROOT / name, target_is_directory=True)
        for name in ("frozen.sha256", "local.sha256", "selection.sha256"):
            for line in (STUDY / name).read_text().splitlines():
                require(
                    digest(work / line[66:]) == line[:64], "首轮校验不符 " + line[66:]
                )
        for mode in ("predict", "score"):
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    module / "continuity_blind.py",
                    mode,
                    cache.resolve(),
                    "--out",
                    work / "report",
                ],
                check=True,
                cwd=work,
            )
        for name in ("games.json", "plays.csv", "results.json", "predictions.json"):
            require(
                digest(work / "report" / name) == digest(STUDY / "validation" / name),
                "首轮复算不符 " + name,
            )
        print("首轮两版封存牌谱、逐手、逐盘和汇总一致")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "cache", type=Path, nargs="?", default=ROOT / "build/v183/validation"
    )
    reproduce(cli.parse_args().cache)
