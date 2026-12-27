"""V16 paired development replay. Do not use held-out walls as controls."""

import argparse
import sys
import tempfile
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vision/tiles"))
from assessment import read, saved
from blind import digest, fingerprint
from recheck_controls import unpack
from reconcile_audit import require
from recovery_audit import evaluate, summarize

EXPECTED = {"regular": 60, "stress": 24, "clips": 4}


def bundles(build):
    folders = [
        f"{v}/{w}" for v in ("v15c", "v15b", "v15") for w in ("rounds", "stress")
    ]
    folders += [f"v{n:02}/rounds" for n in range(14, 5, -1)] + ["v06/checked-clips"]
    for name in folders:
        root = build / name
        for video in sorted(root.glob("????????????????/video.mp4")):
            j = video.parent
            group = {"stress": "stress", "checked-clips": "clips"}.get(
                root.name, "regular"
            )
            if name.startswith("v15"):
                a = root.parent / "sealed/baseline"
            else:
                a = build / "v14" / ("current" if name == "v14/rounds" else "replay")
            b = (
                build
                / "v15c/sealed"
                / ("current" if name.startswith("v15c/") else "replay")
            )
            yield group, j, {"v14": a / j.name, "v15c": b / j.name}


def run(build, output, cache):
    jobs = list(bundles(build))
    require(
        Counter(g for g, _, _ in jobs) == EXPECTED
        and len({j.name for _, j, _ in jobs}) == 88,
        "历史样本数量不符",
    )
    files = {
        "observer": fingerprint(profile="v16"),
        "controls": digest(Path(__file__)),
        "audit": digest(Path(__file__).parents[1] / "vision/tiles/recovery_audit.py"),
    }
    records = []
    cache.mkdir(parents=True, exist_ok=True)
    for group, j, paths in jobs:
        target = cache / (j.name + ".json")
        if target.is_file():
            item = read(target)
            require(
                item.pop("revision") == files
                and item["source"] == digest(j / "video.mp4")
                and item["labels"] == digest(j / "frames.jsonl")
                and item["receipts"]
                == {k: read(p / "receipt.json")["output"] for k, p in paths.items()},
                "缓存版本或输入不一致，请指定新的缓存目录",
            )
        else:
            with ExitStack() as stack:
                folders = {k: stack.enter_context(unpack(p)) for k, p in paths.items()}
                item = evaluate(j, folders, development=True, controls=True)
            item.update(group=group, labels=digest(j / "frames.jsonl"))
            with tempfile.TemporaryDirectory(dir=cache) as tmp:
                part = Path(tmp) / "record.json"
                saved(part, dict(item, revision=files))
                part.rename(target)
        require(item["full"] == (group != "clips"), "片段混入整盘")
        records.append(item)
        print(
            len(records), j, item["seed"], item["stats"]["v16"].get("exact"), flush=True
        )
    require(len({r["wall"] for r in records}) == 88, "历史牌墙重复")
    total = {}
    for k in EXPECTED:
        rows = [r for r in records if r["group"] == k]
        total[k] = summarize(rows)
        total[k]["areas"] = {
            rule: summarize([r for r in rows if r["rule"] == rule])
            for rule in ("sc", "cs")
        }
    require(
        total["regular"]["frames"] + total["stress"]["frames"] == 46367
        and total["clips"]["frames"] == 400,
        "历史帧数不符",
    )
    for k, ref in (
        ("regular", (2013, 2527, 2080, 2204, 151, 185)),
        ("stress", (693, 906, 675, 780, 46, 62)),
    ):
        old = total[k]["stats"]["v15c"]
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
            )
            == ref,
            "旧版结果无法复现",
        )
    output.mkdir(exist_ok=True, parents=True)
    saved(output / "development.json", total)
    saved(output / "development-pairs.json", records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("build", "output", "cache"):
        p.add_argument(arg, type=Path)
    run(**vars(p.parse_args()))
