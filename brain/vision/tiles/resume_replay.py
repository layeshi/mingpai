"""Resume only the existing V18 jobs. Never reselect after the camera plan is saved."""

import argparse
from pathlib import Path

from action_rounds import generate, wall, wall_id


def resume(root, safety=False):
    generate.JOBS = (root / "rounds").resolve()
    list_path = (
        Path(__file__).resolve().parents[2] / "evidence/vision-replay/selection.json"
    )
    if safety:
        list_path = list_path.with_name("safety-selection.json")
    selected = generate.read(list_path)
    jobs = {}
    for file in generate.JOBS.glob("*/status.json"):
        status = generate.read(file)
        key = wall_id(wall(status["seed"]))
        if key not in selected or key in jobs or status["id"] != file.parent.name:
            raise ValueError("任务与登记的八盘不一致")
        jobs[key] = file.parent
    if len(jobs) != 8:
        raise ValueError("请先完成八盘选样")
    for key in selected:
        job = jobs[key]
        generate.render(job)
        if generate.read(job / "status.json")["state"] != "done":
            raise RuntimeError(f"请检查渲染进度 {job}")
        print("done", job, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--safety", action="store_true")
    resume(**vars(parser.parse_args()))
