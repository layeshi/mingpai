"""Check or restore previously sealed V15 predictions without replacing existing files."""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vision/tiles"))
from blind import verify
from recheck_controls import unpack
from reconcile_audit import require
from reconcile_report import batches, observers


def restore(root, profile, check):
    pairs = json.loads((root / "sealed-predictions.json").read_text())
    groups = batches(root)
    require(
        set(pairs) == {j.name for jobs in groups.values() for j in jobs},
        "封存的两组预测不完整",
    )
    count = 0
    for jobs in groups.values():
        for job in jobs:
            for name, v in observers(profile):
                sealed = root / "sealed" / name / job.name
                folder = root / name / job.name
                with unpack(sealed) as raw:
                    receipt = verify(job / "video.mp4", raw)
                    require(
                        receipt["profile"] == v
                        and receipt["output"] == pairs[job.name][v],
                        "封存预测校验失败",
                    )
                    for filename in ("receipt.json", "tracks.jsonl"):
                        old = folder / filename
                        if old.exists():
                            require(
                                old.read_bytes() == (raw / filename).read_bytes(),
                                "已存在不同文件，保留原件",
                            )
                        elif not check:
                            folder.mkdir(exist_ok=True, parents=True)
                            with tempfile.TemporaryDirectory(dir=folder) as td:
                                part = Path(td) / filename
                                part.write_bytes((raw / filename).read_bytes())
                                os.link(part, old)
                    if not check:
                        require(
                            verify(job / "video.mp4", folder) == receipt,
                            "解压结果不一致",
                        )
                    count += 1
    return count


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("profile", choices=("v15", "v15b", "v15c"))
    p.add_argument("--check", action="store_true", help="仅校验，不保留解压副本")
    a = p.parse_args()
    print(a.profile, restore(a.root, a.profile, a.check), "份预测校验通过")
