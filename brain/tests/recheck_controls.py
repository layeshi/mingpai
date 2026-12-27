"""Reproduce V15B and V15C from earlier observations on previously scored walls."""

import argparse
import gzip
import json
import shutil
import sys
import tempfile
from collections import Counter
from contextlib import ExitStack, contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vision/tiles"))
from action_audit import provenance
from assessment import assess, read, saved
from blind import verify
from position_review import Check
from rechecked import Review
from reconcile import ReconciledInventory
from reconcile_audit import frame_delta, inspect, require
from reconcile_controls import bundles as earlier
from reconcile_controls import count_all, measure, stats
from reconcile_report import difference
from round_metrics import bag, side
from transfer_window import TransferInventory

GROUPS = {"history": 36, "clips": 4, "first_rounds": 8, "first_stress": 8}


def versions(final):
    return ("v15b", "v15c") if final else ("v15", "v15b")


def bundles(build, old, new, final=False):
    for group, paths in (
        ("history", [f"v{i:02}/rounds" for i in range(14, 5, -1)]),
        ("clips", ["v06/checked-clips"]),
        ("first_rounds", ["v15/rounds"]),
        ("first_stress", ["v15/stress"]),
    ):
        before = old / (
            "current" if not final and group.startswith("first_") else "replay"
        )
        for parent in paths:
            for video in sorted((build / parent).glob("????????????????/video.mp4")):
                j = video.parent
                yield group, j, before / j.name, new / j.name

    if final:
        for name in ("rounds", "stress"):
            for video in sorted(
                (build / "v15b" / name).glob("????????????????/video.mp4")
            ):
                j = video.parent
                yield "second_" + name, j, old / "current" / j.name, new / j.name


@contextmanager
def unpack(folder):
    if (folder / "tracks.jsonl").is_file():
        yield folder
        return
    with tempfile.TemporaryDirectory() as temporary:
        pred = Path(temporary)
        shutil.copyfile(folder / "receipt.json", pred / "receipt.json")
        with (
            gzip.open(folder / "tracks.jsonl.gz", "rb") as src,
            (pred / "tracks.jsonl").open("xb") as dst,
        ):
            shutil.copyfileobj(src, dst)
        yield pred


def review_arm(bypass):
    observer = Review()
    if bypass == "transfer":
        observer.inventory = ReconciledInventory()
    elif bypass == "return":
        observer._returning = lambda row: None
    elif bypass == "landing":
        observer._review = lambda row: None
        observer.recent.check = lambda row, last: None
    elif bypass == "extra":
        observer._candidate = lambda row: None
    return observer


def final_arm(bypass):
    observer = Check()
    if bypass == "separate":
        observer.inventory._groups = TransferInventory._groups.__get__(
            observer.inventory
        )
    elif bypass == "brief":
        observer.inventory._settle = lambda row, items: None
    elif bypass == "peers":
        observer._companions = lambda row, current: None
        observer._named = lambda row: None
    elif bypass == "landing":
        observer._turn = lambda row, e, t: e
        observer._possible_pair = lambda row, current: None
        observer._reentry = lambda row, current: None
        observer._preserve = lambda t, row: None
    elif bypass == "split":
        observer._split_hand = lambda row: None
    return observer


def controlled(job, a, b, full, final):
    first, last = versions(final)
    make = final_arm if final else review_arm
    labels = (
        ("separate", "brief", "peers", "landing", "split")
        if final
        else ("transfer", "return", "landing", "extra")
    )
    arms = {k: make(k) for k in ("full", *labels)}
    keys = [first, *arms]
    history = {k: [] for k in keys}
    totals = {k: Counter() for k in keys}
    plays = {k: [] for k in keys}
    with (a / "tracks.jsonl").open() as old, (b / "tracks.jsonl").open() as new:
        for i, (before, after) in enumerate(zip(old, new, strict=True)):
            source = json.loads(before)
            if source["reset"]:
                arms = {k: make(k) for k in arms}
            rows = {first: source}
            for k, observer in arms.items():
                if k != "full" and not full:
                    continue
                pred = (
                    observer.step(dict(source, reset=False))
                    if source["reset"]
                    else observer.step(source)
                )
                rows[k] = dict(pred, reset=source["reset"])
            require(
                rows["full"] == json.loads(after),
                f"无法从 {first} 观测复现 {last} 第 {i} 帧",
            )
            for k, row in rows.items():
                history[k].append(row["memory"]["items"])
                totals[k]["conflict_frames"] += int(row["memory"]["conflict"])
                plays[k].extend(
                    dict(e, frame=i, segment=row["segment"])
                    for e in row["changes"]
                    if e["kind"] == "discard"
                )
    if full:
        measure(job, history, totals, plays)
    return totals


def compare(group, job, prior, current, final=False):
    first, last = versions(final)
    full = group != "clips"
    with ExitStack() as stack:
        previous = stack.enter_context(unpack(prior))
        now = stack.enter_context(unpack(current))
        root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        stats_by_version = {}
        receipts = {}
        reports = []
        for p, v in ((previous, first), (now, last)):
            receipt = verify(job / "video.mp4", p)
            require(receipt["profile"] == v, "回归观察版本错误")
            receipts[v] = receipt["output"]
            dest = root / v
            r = assess(job, p, dest, require_full=full, development=True)
            stats_by_version[v] = stats(r, dest)
            reports.append(r)
        result = difference(*reports)
        result.update(
            group=group,
            frames=r["frames"],
            wall=r["wall"],
            full=full,
            receipts=receipts,
            **stats_by_version,
        )
        with (
            (now / "tracks.jsonl").open() as tracks,
            (root / last / "ledger.jsonl").open() as ledger,
        ):
            result["sources"] = provenance(tracks, map(json.loads, ledger), True, True)
        result["transfers"] = inspect(job, previous, now, r, last, first)
        controls = controlled(job, previous, now, full, final)
        if full:
            for label, v in ((first, first), ("full", last)):
                require(
                    all(
                        controls[label][key] == n
                        for key, n in result[v]["state"].items()
                    ),
                    "局面复算不一致",
                )
                require(
                    controls[label]["delivered_correct"]
                    == result[v]["delivered"]["visible_correct"],
                    "实际报出复算不一致",
                )
            result["controls"] = {
                ("no_" + k if k not in (first, "full") else k): {
                    n: c[n]
                    for n in (
                        "river_exact",
                        "hand_exact",
                        "meld_exact",
                        "exact",
                        "conflict_frames",
                        "delivered_correct",
                        "discard_extra",
                        "left_behind",
                        "meld_complete",
                    )
                }
                for k, c in controls.items()
            }
        return result


def finish(out, records, final=False):
    groups = GROUPS | {"second_rounds": 8, "second_stress": 8} if final else GROUPS
    require(
        len(records) == len({r["wall"] for r in records}) == sum(groups.values()),
        "牌墙重复或回归不完整",
    )
    summary = {"development": True}
    for group, n in groups.items():
        rows = [r for r in records if r["group"] == group]
        require(
            len(rows) == n and all(r["full"] == (group != "clips") for r in rows),
            "整盘与短片混算",
        )
        g = summary[group] = {"games": n, "frames": sum(r["frames"] for r in rows)}
        for k in versions(final):
            g[k] = {m: count_all(r[k][m] for r in rows) for m in rows[0][k]}
        g["changes"] = {
            field: count_all(r["points"][field]["totals"] for r in rows)
            for field in rows[0]["points"]
        }
        g["transfers"] = count_all(r["transfers"]["counts"] for r in rows)
        if group != "clips":
            g["controls"] = {
                label: count_all(r["controls"][label] for r in rows)
                for label in rows[0]["controls"]
            }
    out.mkdir(parents=True, exist_ok=True)
    saved(out / "development.json", summary)
    saved(out / "development-pairs.json", records)


def compare_v14(build, previous, current, final=False):
    results = []
    for job, old, report in earlier(build, previous):
        summary = read(report / "report.json")
        counts = Counter()
        deficits = []
        with unpack(current / job.name) as now:
            for folder, profile in ((old, "v14"), (now, versions(final)[1])):
                require(
                    verify(job / "video.mp4", folder)["profile"] == profile,
                    "开发预测版本不符",
                )
            with (
                (old / "tracks.jsonl").open() as a,
                (now / "tracks.jsonl").open() as b,
                (job / "frames.jsonl").open() as truth,
            ):
                for f, (left, right, label) in enumerate(zip(a, b, truth, strict=True)):
                    x, y = json.loads(left), json.loads(right)
                    require(x["frame"] == y["frame"] == f, "旧盘对照帧号不符")
                    before, after = bag(x["memory"]["items"]), bag(y["memory"]["items"])
                    if before == after:
                        continue
                    r = json.loads(label)
                    require(r["frame"] == f, "标注帧号不符")
                    expected = bag(
                        [
                            dict(t, seat=side(t["seat"], summary["viewer"]))
                            for t in r["tiles"]
                        ]
                    )
                    frame_delta(f, before, after, expected, counts, deficits)
        results.append(
            {
                "seed": summary["seed"],
                "full": summary["full"],
                "counts": counts,
                "new_errors": deficits,
            }
        )
    require(
        sum(r["full"] for r in results) == 36 and len(results) == 40, "旧盘复验不全"
    )
    return {
        "development": True,
        "rounds": count_all(r["counts"] for r in results if r["full"]),
        "records": results,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prior", type=Path, help="包含 current 和 replay 的前一轮归档根目录")
    p.add_argument("current", type=Path, help="本轮回归预测目录")
    p.add_argument("output", type=Path)
    p.add_argument("--build", type=Path, default=Path("build"))
    p.add_argument(
        "--previous", type=Path, help="可选，提供 V14 常规评分目录以逐帧比较 V14"
    )
    p.add_argument("--final", action="store_true", help="从 V15B 的 72 段归档复核 V15C")
    a = p.parse_args()
    finish(
        a.output,
        [
            compare(*args, final=a.final)
            for args in bundles(a.build, a.prior, a.current, a.final)
        ],
        a.final,
    )
    if a.previous:
        saved(
            a.output / "versus-v14-frames.json",
            compare_v14(a.build, a.previous, a.current, a.final),
        )
