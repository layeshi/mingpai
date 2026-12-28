"""Seal both versions on all eight new videos before opening any annotations."""

import argparse
import time
from pathlib import Path

from recovery_report import (
    ROOT,
    Study,
    guard,
    predict_one,
    read,
    require,
    saved,
    checked,
)

STUDY = Study(ROOT / "brain/evidence/vision-replay", "v17", "v18", 203)
VERSIONS = ("v17", "v18")


def jobs(root):
    result = sorted(p.parent for p in (root / "rounds").glob("*/status.json"))
    require(len(result) == 8, "需要全部八盘")
    return result


def verify_batch(root):
    guard(STUDY)
    receipts = []
    for job in jobs(root):
        pair = {"clip": job.name}
        for version in VERSIONS:
            receipt = checked(
                job / "video.mp4", root / "sealed" / version / job.name, version
            )
            require(
                receipt["input"] == pair.setdefault("input", receipt["input"]),
                "录像不同",
            )
            pair[version] = receipt["output"]
        receipts.append(pair)
    for k in ("input", *VERSIONS):
        require(len({r[k] for r in receipts}) == 8, "重复录像或预测")
    return receipts


def observe_batch(root, wait):
    remaining = set(jobs(root))
    while remaining:
        for job in sorted(remaining):
            status = read(job / "status.json")
            require(
                status["state"] in ("queued", "running", "done"),
                "生成暂停或失败 " + job.name,
            )
            if status["state"] == "done":
                for version in VERSIONS:
                    predict_one(root, job, version, version, STUDY)
                remaining.remove(job)
        if remaining:
            require(wait, "仍有录像未完成，可用 --wait 等待")
            time.sleep(20)
    saved(root / "sealed-predictions.json", verify_batch(root))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--wait", action="store_true")
    args = cli.parse_args()
    observe_batch(args.root, args.wait)
