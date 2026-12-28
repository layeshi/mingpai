"""Restore the second frozen book in a temporary tree and recheck both studies."""

import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from blind import digest
from continuity_first import HOME, ROOT, STUDY, reproduce
from recovery_report import require


def recheck():
    reproduce(ROOT / "build/v183/validation")
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        module = work / "brain/vision/tiles"
        shutil.copytree(HOME, module, ignore=shutil.ignore_patterns("__pycache__"))
        subprocess.run(
            [
                "git",
                "apply",
                "--no-index",
                "--whitespace=nowarn",
                STUDY / "safety/revision.patch",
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
        for mode in ("predict", "score"):
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    module / "continuity_blind.py",
                    mode,
                    ROOT / "build/v183/revision",
                    "--out",
                    work / "report",
                ],
                cwd=work,
                check=True,
            )
        for name in ("games.json", "plays.csv", "results.json", "predictions.json"):
            require(
                digest(work / "report" / name)
                == digest(STUDY / "revision/holdout" / name),
                "修订轮复算不符 " + name,
            )
        print("修订轮两版封存牌谱、逐手、逐盘和汇总一致")


if __name__ == "__main__":
    recheck()
