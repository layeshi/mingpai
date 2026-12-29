"""Validate a remote render against its frozen local plan before exposing it.

Prediction files and their receipts live elsewhere. This utility never writes to
the sealed prediction directory or supplies metadata to an inference worker.
"""

import argparse
import fcntl
from pathlib import Path
import os
import shutil
import tarfile
import tempfile
import stat

from blind import digest
from public_blind import guard, read
from stay_rounds import generate
from audit import validate

FILES = ("video.mp4", "frames.jsonl")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unchanged(root, r):
    job = root / r["group"] / r["clip"]
    for key in ("plan", "settings"):
        require(digest(job / (key + ".json")) == r[key], "冻结计划或规格已变化")
    return job


def validate_package(root, r, stage):
    job = unchanged(root, r)
    receipt = read(stage / "receipt.json")
    require(receipt["clip"] == r["clip"], "渲染收据盘号不符")
    require(
        receipt["outputs"] == {k: digest(stage / k) for k in FILES}, "渲染文件摘要不符"
    )
    for k in ("plan.json", "settings.json", "events.json"):
        shutil.copyfile(job / k, stage / k)
    require(__debug__, "请启用断言核对录像")
    stats = validate(stage)
    require(
        stats["frames"] == read(job / "settings.json")["frames"]
        and stats["tiles"] == 108 * stats["frames"],
        "帧数或实体数不符",
    )
    generate.write(
        stage / "checked.json",
        dict(
            group=r["group"],
            slot=r["slot"],
            clip=r["clip"],
            plan=r["plan"],
            settings=r["settings"],
            freeze=digest(root / "freeze.json"),
            render=receipt,
            validated={k: stats[k] for k in ("frames", "tiles", "wall_faces")},
        ),
    )
    for k in ("plan.json", "settings.json", "events.json"):
        (stage / k).unlink()


def unpack(archive, stage):
    names = set()
    with tarfile.open(archive, mode="r:") as tar:
        for member in tar:
            key = member.name
            require(
                member.isreg()
                and key in (*FILES, "receipt.json")
                and key not in names
                and 0 < member.size < 1024**3,
                "渲染返回文件不符",
            )
            with tar.extractfile(member) as src, (stage / key).open("xb") as out:
                shutil.copyfileobj(src, out)
            names.add(key)
    require(names == set((*FILES, "receipt.json")), "渲染返回文件不完整")


def stage_render(root, r, archive, storage):
    with tempfile.TemporaryDirectory(dir=storage) as tmp:
        stage = Path(tmp) / "staged"
        stage.mkdir()
        unpack(archive, stage)
        validate_package(root, r, stage)
        dest = storage / r["clip"]
        require(not dest.exists(), "收件目录已有记录")
        stage.rename(dest)


def install_locked(root, r, stage):
    """The caller holds this batch's render.lock. Never replace a local job."""
    job = unchanged(root, r)
    spec = read(job / "settings.json")
    checked = read(stage / "checked.json")
    require(
        checked["freeze"] == digest(root / "freeze.json")
        and all(
            checked[k] == r[k] for k in ("plan", "settings", "clip", "group", "slot")
        ),
        "交接核验或冻结条件改变",
    )
    receipt = read(stage / "receipt.json")
    require(
        receipt == checked["render"] and receipt["clip"] == r["clip"], "渲染收据有变动"
    )
    for name in FILES:
        f = stage / name
        require(
            stat.S_ISREG(f.lstat().st_mode) and digest(f) == receipt["outputs"][name],
            "文件变化",
        )
    info = read(job / "status.json")
    require(
        info["state"] == "queued"
        and info["done"] == 0
        and info["id"] == job.name
        and info["total"] == spec["frames"]
        and all(info[k] == v for k, v in spec.items()),
        "原任务已启动或规格不符",
    )
    require(
        not any((job / k).exists() for k in (*FILES, "pause", "render.log"))
        and not list(job.glob("part*.mp4")),
        "本机已有渲染文件",
    )
    created = []
    try:
        for name in FILES:
            os.link(stage / name, job / name)
            created.append(name)
        # Visibility is gated by the same atomic write as local rendering.
        generate.update(job, state="done", done=info["total"], error="")
    except BaseException:
        if read(job / "status.json")["state"] == "queued":
            for name in created:
                if os.path.samefile(job / name, stage / name):
                    (job / name).unlink()
        raise
    for name in FILES:
        (stage / name).unlink()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("clip")
    p.add_argument("storage", type=Path)
    p.add_argument("--archive", type=Path)
    p.add_argument("--stage-only", action="store_true")
    args = p.parse_args()
    (entry,) = [r for r in guard(args.root) if r["clip"] == args.clip]
    if args.archive:
        args.storage.mkdir(exist_ok=True, parents=True)
        stage_render(args.root, entry, args.archive, args.storage)
    if not args.stage_only:
        with (args.root / entry["group"] / "render.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            install_locked(args.root, entry, args.storage / entry["clip"])
