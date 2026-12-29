"""V21 holdout isolation and receipts. No scoring before the final seal."""

import argparse
from collections import Counter
from functools import lru_cache
import platform
import gzip
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from assessment import ROOT, read, saved
from blind import digest
from public_audit import HOME, call_results, observations, paired, verify_transfers
from public_observer import ENABLED
from public_challenges import inspect as check_scenario
from public_rounds import assess, check_selection, reserve
from replay_score import score_observed
from resume_blind import RUNTIME, immutable, locked
from resume_score import score, totals
from stay_rounds import wall_id

NAMES = ("secondary", "control", "candidate")
FILES = tuple(
    dict.fromkeys(
        (
            *RUNTIME,
            "web/public_actions.js",
            "public_stream.cjs",
            "public_predict.py",
            "public_observer.py",
            "joint_observer.py",
            *[
                filename
                for stage, filename in (
                    ("occupancy", "occupancy_review.py"),
                    ("meld", "meld_evidence.py"),
                )
                if stage in ENABLED
            ],
        )
    )
)
REGISTRATION = ROOT / ".scratch/vision-public-actions/validation.md"


def check_receipts(items, freeze):
    if (
        len(items) != 20
        or len({r["clip"] for r in items}) != 20
        or len({r["input"] for r in items}) != 20
    ):
        raise ValueError("样本遗漏、重复输入或重复收据")
    if any(r["freeze"] != freeze or set(r["predictions"]) != set(NAMES) for r in items):
        raise ValueError("运行版本或比较分支不符")


def validate(root):
    rows = read(root / "selection.json")
    check_selection(rows, reserve())
    for r in rows:
        job = root / r["group"] / r["clip"]
        if (
            digest(job / "plan.json") != r["plan"]
            or digest(job / "settings.json") != r["settings"]
        ):
            raise ValueError("计划或设置变化")
        plan = read(job / "plan.json")
        spec = read(job / "settings.json")
        if (
            spec["format"] != [1024, 576, 5]
            or spec["start"] != 0
            or spec["frames"] != round(5 * plan["duration"])
            or spec["frames"] / 5 != spec["length"]
        ):
            raise ValueError("必须使用预登记的完整原片")
        cfg = plan["config"]
        if (
            wall_id(plan["record"]["wall"]) != r["wall"]
            or cfg["policy"] != "B11"
            or plan["record"]["version"] != cfg["rule"] + "-v1"
            or cfg["rule"] not in ("cs", "sc")
            or 2 * cfg["seat"] + int(cfg["rule"] == "sc") != r["slot"]
        ):
            raise ValueError("规则、座位或牌墙不符")
    return rows


@lru_cache(maxsize=1)
def tools():
    import cv2
    import numpy

    def version(*args):
        return subprocess.check_output(args, text=True).splitlines()[0].strip()

    return dict(
        python=platform.python_version(),
        opencv=cv2.__version__,
        numpy=numpy.__version__,
        node=version("node", "--version"),
        blender=version("blender", "--version"),
        ffmpeg=version("ffmpeg", "-version"),
    )


def manifest(root):
    from plan import binary

    files = [
        HOME / n
        for n in (*FILES, "public_blind.py", "public_rounds.py", "public_audit.py")
    ]
    files += [
        HOME / "action_rounds.py",
        HOME / "public_challenges.py",
        ROOT / "brain/arena/live_table.py",
        binary("cs-v1"),
    ]
    return {
        "tools": tools(),
        "runtime": {**locked(), **{str(p.relative_to(ROOT)): digest(p) for p in files}},
        "registration": digest(REGISTRATION),
        "selection": digest(root / "selection.json"),
        "approval": digest(root / "admission.json"),
        "stages": list(ENABLED),
    }


def guard(root):
    if (
        read(root / "freeze.json") != manifest(root)
        or read(root / "admission.json")["blocked"]
    ):
        raise ValueError("封存条件改变或旧片验收未过")
    return validate(root)


def freeze(root, recent, historical, reference):
    if (root / "sealed").exists() or (root / "freeze.json").exists():
        raise ValueError("禁止重新冻结")
    blocked = assess(recent, historical, reference)
    if blocked:
        raise ValueError("、".join(blocked))
    if sorted(ENABLED) != read(recent / "summary.json")["modes"]:
        raise ValueError("开发对照与待测开关不同")
    validate(root)
    immutable(
        root / "admission.json",
        dict(
            blocked=blocked,
            inputs=[
                [digest(d / "summary.json"), digest(d / "games.json.gz")]
                for d in (recent, historical, reference)
            ],
        ),
    )
    immutable(root / "freeze.json", manifest(root))


def receipt(root, row, folder=None):
    job = root / row["group"] / row["clip"]
    folder = folder or root / "sealed" / row["clip"]
    return dict(
        clip=row["clip"],
        freeze=digest(root / "freeze.json"),
        input=digest(job / "video.mp4"),
        labels={
            k: digest(job / k) for k in ("frames.jsonl", "record.json", "events.json")
        },
        predictions={
            n: [digest(folder / (n + s)) for s in (".json.gz", ".tracks.gz")]
            for n in NAMES
        },
    )


def ready_rows(root, rows, watch):
    remaining = list(rows)
    while remaining:
        for row in remaining.copy():
            job = root / row["group"] / row["clip"]
            state = read(job / "status.json")["state"]
            if state == "done":
                remaining.remove(row)
                yield row
            elif not watch or state in ("failed", "error", "cancelled", "paused"):
                raise ValueError(f"{job.name} 原片尚未完成 {state}")
        if remaining:
            time.sleep(10)


def predict(root, watch=False):
    rows = guard(root)
    for row in ready_rows(root, rows, watch):
        folder = root / "sealed" / row["clip"]
        job = root / row["group"] / row["clip"]
        if read(job / "status.json")["state"] != "done":
            raise ValueError("原片尚未完成")
        if folder.exists():
            if read(folder / "receipt.json") != receipt(root, row):
                raise ValueError("已有收据不符")
            continue
        folder.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
            runtime = Path(tmp) / "run"
            runtime.mkdir()
            for name in FILES:
                f = runtime / name
                f.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(HOME / name, f)
                if digest(f) != digest(HOME / name):
                    raise ValueError("运行文件复制失败")
            shutil.copyfile(job / "video.mp4", runtime / "clip.mp4")
            original = digest(runtime / "clip.mp4")
            subprocess.run(
                [sys.executable, "-B", "-E", "public_predict.py"],
                cwd=runtime,
                check=True,
            )
            guard(root)
            if digest(job / "video.mp4") != original:
                raise ValueError("录像发生变化")
            out = Path(tmp) / "output"
            out.mkdir()
            for name in NAMES:
                for suffix in (".json.gz", ".tracks.gz"):
                    filename = name + suffix
                    (runtime / filename).rename(out / filename)
            immutable(out / "receipt.json", receipt(root, row, out))
            out.rename(folder)
        print("sealed", row["clip"], flush=True)
    immutable(root / "predictions.json", verify(root))


def verify(root):
    items = []
    for r in guard(root):
        item = receipt(root, r)
        if read(root / "sealed" / r["clip"] / "receipt.json") != item:
            raise ValueError("封存后内容改变")
        items.append(item)
    check_receipts(items, digest(root / "freeze.json"))
    return items


def grade(root):
    if read(root / "predictions.json") != verify(root):
        raise ValueError("所有输入和输出必须先封存")
    games = []
    for row in validate(root):
        job = root / row["group"] / row["clip"]
        folder = root / "sealed" / row["clip"]
        books = {
            n: json.loads(gzip.decompress((folder / (n + ".json.gz")).read_bytes()))
            for n in NAMES
        }
        g = score(job, books)
        g.update(
            batch=row["group"],
            group="stress" if row["group"] == "stress" else "regular",
            metrics={},
        )
        for n, b in books.items():
            _, states, emitted, packs, conflict = observations(
                gzip.decompress((folder / (n + ".tracks.gz")).read_bytes()), ()
            )
            rec = [{"frame": r["frame"], n: r[g["rule"]]} for r in b["records"]]
            inputs = ({n: states}, {n: conflict}, emitted, rec, b["plays"])
            g["metrics"][n] = score_observed(job, g["group"], False, inputs, (n,))[
                "stats"
            ][n]
            if n == "candidate":
                g[n].update(proofs=b["proofs"], turnovers=b["turnovers"])
                g["calls"] = call_results(job, g, packs)
                g["unverified"] = verify_transfers(
                    read(job / "plan.json")["events"], g["viewer"], b
                )
        if row["group"] == "stress":
            g["scenario"] = check_scenario(job, row["slot"], g)
        games.append(g)
    report = {}
    cohorts = {
        group: [g for g in games if group in (g["batch"], g["group"])]
        for group in ("rounds", "repeat", "regular", "stress")
    }
    for field in ("rule", "viewer"):
        for value in sorted({g[field] for g in cohorts["regular"]}):
            cohorts[field + "-" + str(value)] = [
                g for g in cohorts["regular"] if g[field] == value
            ]
    for group, cohort in cohorts.items():

        def byhand(name):
            return {
                (g["seed"], t["frame"]): t[name]["ok"]
                for g in cohort
                for t in g["turns"]
            }

        report[group] = {n: totals(cohort, n) for n in NAMES}
        report[group]["paired"] = paired(byhand("control"), byhand("candidate"))
        report[group]["seats"] = {}
        for seat in (1, 2, 3):
            calls = [c for g in cohort for c in g["calls"] if c["seat"] == seat]
            report[group]["seats"][str(seat)] = dict(
                total=len(calls),
                formed=sum(c["first"] is not None for c in calls),
                first_2s=sum(
                    c["first"] is not None and c["first"] < c["start"] + 10
                    for c in calls
                ),
            )
        report[group]["unverified"] = [
            (g["seed"], event) for g in cohort for event in g["unverified"]
        ]
        for version in NAMES:
            counts = Counter()
            for g in cohort:
                counts.update(g["metrics"][version])
            report[group][version]["vision"] = dict(counts)
    regular = report["regular"]
    auto = regular["candidate"]
    report["automatic_target_met"] = (
        auto["plays"] > 0
        and 100 * auto["valid"] >= 65 * auto["plays"]
        and auto["valid"] > regular["control"]["valid"]
        and regular["paired"]["without_best"] > 0
        and not any(
            report[group]["unverified"]
            or any(
                report[group]["candidate"][k]
                for k in ("wrong", "unsafe", "changed_after_report")
            )
            for group in ("regular", "stress")
        )
    )
    if read(root / "predictions.json") != verify(root):
        raise ValueError("计分时封存失效")
    saved(root / "scored-games.json", games)
    saved(root / "scored-summary.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("freeze", "predict", "verify", "grade"))
    p.add_argument("root", type=Path)
    p.add_argument("--watch", action="store_true", help="按原片完成顺序逐盘封存")
    p.add_argument("--audits", type=Path, nargs=3)
    args = p.parse_args()
    if args.mode == "freeze":
        if not args.audits:
            p.error("需要旧片、历史和原视觉对照档案")
        freeze(args.root, *args.audits)
    elif args.mode == "predict":
        predict(args.root, args.watch)
    else:
        {"verify": verify, "grade": grade}[args.mode](args.root)
