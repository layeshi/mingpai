"""Render the locked studio plans on this Mac and seal both books without scoring."""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from assessment import read
from blind import digest
from continuity_blind import batch, seal, sealed
from recovery_report import require
from stay_rounds import generate


def render(root):
    rows = batch(root)
    with ThreadPoolExecutor(max_workers=1) as pool:
        tasks = []
        for n, row in enumerate(rows, 1):
            generate.JOBS = (root / row["group"]).resolve()
            job = generate.JOBS / row["clip"]
            require(digest(job / "plan.json") == row["plan"], "计划发生变化")
            if tasks and tasks[-1].done():
                tasks[-1].result()
            print(time.ctime(), n, "render", job.name, flush=True)
            generate.render(job)
            require(read(job / "status.json")["state"] == "done", "摄影台暂停")
            print(time.ctime(), n, "rendered", job.name, flush=True)
            tasks.append(pool.submit(sealed, root, row, True))
        for task in tasks:
            task.result()
    seal(root)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    render(p.parse_args().root)
