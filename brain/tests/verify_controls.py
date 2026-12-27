"""Rebuild V17 from verified historical observations, disabling one change at a time."""

import argparse
import gzip
import shutil
import sys
import tempfile
from collections import Counter
from contextlib import ExitStack, contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vision/tiles"))
from assessment import read, saved
from blind import digest, fingerprint
from recheck_controls import unpack
from reconcile_audit import require
from recovery_audit import evaluate, summarize
from recovery_controls import bundles as earlier

EXPECTED = {"regular": 76, "stress": 32, "clips": 4}


def bundles(build):
    for batch in ("rounds", "repeat", "stress"):
        for video in sorted((build / "v16" / batch).glob("????????????????/video.mp4")):
            j = video.parent
            base = build / "v16/sealed"
            yield (
                ("stress" if batch == "stress" else "regular"),
                j,
                {"v14": base / "baseline" / j.name, "v16": base / "current" / j.name},
            )
    yield from earlier(build)


@contextmanager
def labeled(job):
    if (job / "frames.jsonl").exists():
        yield job
        return
    with tempfile.TemporaryDirectory() as d:
        copy = Path(d) / job.name
        copy.mkdir()
        for name in (
            "video.mp4",
            "plan.json",
            "settings.json",
            "record.json",
            "events.json",
        ):
            (copy / name).symlink_to((job / name).resolve())
        with (
            gzip.open(job / "frames.jsonl.gz", "rb") as src,
            (copy / "frames.jsonl").open("xb") as dest,
        ):
            shutil.copyfileobj(src, dest)
        yield copy


def run(build, output, cache):
    jobs = list(bundles(build))
    require(
        Counter(g for g, _, _ in jobs) == EXPECTED
        and len({j.name for _, j, _ in jobs}) == 112,
        "历史样本数量不符",
    )
    base = Path(__file__).resolve().parents[1] / "vision/tiles"
    rev = {
        "observer": fingerprint(profile="v17"),
        "control": digest(Path(__file__)),
        "audit": {
            p: digest(base / p)
            for p in (
                "verify_audit.py",
                "recovery_audit.py",
                "ledger.py",
                "round_metrics.py",
                "action_audit.py",
                "discards.py",
            )
        },
    }
    records = []
    cache.mkdir(parents=True, exist_ok=True)
    for group, job, paths in jobs:
        target = cache / (job.name + ".json")
        with labeled(job) as j:
            if target.is_file():
                item = read(target)
                require(
                    item.pop("revision") == rev
                    and item["source"] == digest(j / "video.mp4")
                    and item["labels"] == digest(j / "frames.jsonl")
                    and item["receipts"]
                    == {
                        k: read(p / "receipt.json")["output"] for k, p in paths.items()
                    },
                    "缓存、观测或输入不一致，请另用新目录",
                )
            else:
                with ExitStack() as stack:
                    folders = {
                        k: stack.enter_context(unpack(p)) for k, p in paths.items()
                    }
                    item = evaluate(
                        j, folders, development=True, controls=True, current="v17"
                    )
                item.update(group=group, labels=digest(j / "frames.jsonl"))
                with tempfile.TemporaryDirectory(dir=cache) as tmp:
                    part = Path(tmp) / "record.json"
                    saved(part, dict(item, revision=rev))
                    part.rename(target)
        require(item["full"] == (group != "clips"), "片段混入整盘")
        records.append(item)
        print(len(records), item["seed"], item["stats"]["v17"]["exact"], flush=True)
    require(len({r["wall"] for r in records}) == 112, "历史牌墙重复")
    total = {}
    for k in EXPECTED:
        rows = [r for r in records if r["group"] == k]
        total[k] = summarize(rows)
        total[k]["areas"] = {
            rule: summarize([r for r in rows if r["rule"] == rule])
            for rule in ("sc", "cs")
        }
    require(
        total["regular"]["frames"] + total["stress"]["frames"] == 60006
        and total["clips"]["frames"] == 400,
        "帧数不符",
    )
    for k, ref in (
        ("regular", (2614, 3205, 2606, 2796, 195, 237)),
        ("stress", (962, 1254, 922, 1088)),
        ("clips", (1, 16, 16, 16)),
    ):
        old = total[k]["stats"]["v16"]
        require(
            tuple(
                old[n]
                for n in (
                    "exact",
                    "checkpoints",
                    "river_exact",
                    "river_points",
                    "both",
                    "claims",
                )
            )[: len(ref)]
            == ref,
            "不能重现历史 V16",
        )
    output.mkdir(exist_ok=True, parents=True)
    saved(output / "development.json", total)
    saved(output / "development-pairs.json", records)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("build", "output", "cache"):
        cli.add_argument(k, type=Path)
    run(**vars(cli.parse_args()))
