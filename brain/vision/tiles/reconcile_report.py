"""Two sealed cohorts for V15. Read all 32 receipts before any game answers."""

import argparse
from collections import Counter
from pathlib import Path

from action_audit import audit as deliveries
from assessment import ROOT, check_meta, read, run, saved
from blind import predict, verify
from check_assessment import crosscheck
from claim_audit import scores
from reconcile_audit import inspect, require
from version_report import render

GROUPS = ("rounds", "stress")
SOURCES = ROOT / "brain/evidence/vision-reconcile"


def observers(profile):
    require(profile in ("v15", "v15b", "v15c"), "仅支持 V15 系列观察")
    return (("baseline", "v14"), ("current", profile))


def batches(root):
    result = {}
    for name in GROUPS:
        jobs = sorted(
            p.parent for p in (root / name).glob("????????????????/video.mp4")
        )
        require(len(jobs) == 8, f"{name} 需要八盘完整录像")
        result[name] = jobs
    require(
        len({j.name for group in result.values() for j in group}) == 16, "录像编号重复"
    )
    return result


def seal(root, videos, profile="v15"):
    results = {}
    for name, jobs in videos.items():
        pairs = []
        for j in jobs:
            a, b = [
                verify(j / "video.mp4", root / d / j.name)
                for d, _ in observers(profile)
            ]
            require(
                a.get("profile") == "v14"
                and b.get("profile") == profile
                and a["input"] == b["input"],
                "缺少同盘两版预测",
            )
            pairs.append(
                {"video": a["input"], "v14": a["output"], profile: b["output"]}
            )
        results[name] = pairs
    require(
        len({p["video"] for pairs in results.values() for p in pairs}) == 16,
        "两组录像重复",
    )
    return results


def check_split(videos, profile="v15"):
    folder = SOURCES / {"v15": "", "v15b": "recheck", "v15c": "final"}[profile]
    spec = read(folder / "splits.json")
    known = set()
    for group, jobs in videos.items():
        allowed = {r["wall"]: r for r in spec["groups"][group]}
        for job in jobs:
            plan, settings, _, wall, full = check_meta(job)
            require(
                full and wall in allowed and wall not in known, "重复牌墙或未按约定抽样"
            )
            original = allowed[wall]
            require(
                all(original[k] == plan["config"][k] for k in ("rule", "seat", "seed"))
                and settings["format"] == [1024, 576, 5]
                and original["frames"] == settings["frames"]
                and original["glances"] == plan.get("glances", []),
                "动作机位或格式不符",
            )
            known.add(wall)


def difference(old, new):
    require(
        old["wall"] == new["wall"] and old["frames"] == new["frames"], "牌墙或长度不符"
    )
    differences = {}
    for field in ("exact", "river_exact", "meld_exact", "hand_exact", "public_exact"):
        pair = Counter()
        changed = []
        for a, b in zip(
            old["state"]["positions"], new["state"]["positions"], strict=True
        ):
            require(
                (a["frame"], a["action"]) == (b["frame"], b["action"]), "检查点错位"
            )
            if field != "exact" and not a["counts"].get(
                field.replace("_exact", "_points")
            ):
                continue
            before, after = [v["counts"].get(field, 0) for v in (a, b)]
            pair[f"{before}to{after}"] += 1
            if before != after:
                changed.append({"frame": a["frame"], "now_correct": bool(after)})
        differences[field] = {"totals": pair, "changed": changed}
    return {"seed": old["seed"], "rule": old["rule"], "points": differences}


def label_page(out, group):
    path = out / "index.html"
    text = path.read_text()
    target, link, title = (
        ("stress/index.html", "查看专项组", "常规盲测")
        if group == "rounds"
        else ("../index.html", "返回常规组", "专项盲测")
    )
    text = text.replace("<h1>同盘记牌对照</h1>", f"<h1>{title} · 同盘记牌对照</h1>")
    text = text.replace(
        "选一盘看各项变化，打开回看可定位到具体画面。",
        f'本组 8 盘，成绩单列。<a href="{target}">{link}</a>',
    )
    path.write_text(text)


def score(root, out, evidence, current="v15"):
    videos = batches(root)
    manifest = seal(root, videos, current)
    evidence.mkdir(parents=True, exist_ok=True)
    saved(evidence / "prediction-pairs.json", manifest)
    check_split(videos, current)
    for name, jobs in videos.items():
        report = out if name == "rounds" else out / "stress"
        data = evidence if name == "rounds" else evidence / "stress"
        data.mkdir(parents=True, exist_ok=True)
        rows = {}
        for sub, profile in observers(current):
            target = report / sub
            pred = root / sub
            if not target.exists():
                run(jobs, pred, target, require_full=True)
            rows[profile] = []
            checks = []
            claims = Counter()
            for n, j in enumerate(jobs, 1):
                folder = target / str(n)
                info = read(folder / "report.json")
                require(
                    info["clip"] == j.name and not info["development"],
                    "报告未对应独立录像",
                )
                checks.append(crosscheck(j, pred / j.name, folder, info))
                rows[profile].append(info)
                claims.update(scores(info))
                saved(data / f"{sub}-{info['rule']}-{info['seed']}.json", info)
            saved(data / (sub + "-checks.json"), checks)
            audit = deliveries(target, pred)
            saved(data / (sub + "-audit.json"), audit)
            summary = read(target / "summary.json")
            summary["claims"] = claims
            summary["delivered"] = Counter()
            for item in audit:
                summary["delivered"].update(item["at_report"])
            saved(data / (sub + ".json"), summary)
        render(report, ("v14", current))
        label_page(report, name)
        saved(
            data / "checkpoints.json",
            [difference(a, b) for a, b in zip(rows["v14"], rows[current], strict=True)],
        )
        changes = [
            inspect(
                j, root / "baseline" / j.name, root / "current" / j.name, r, current
            )
            for j, r in zip(jobs, rows[current], strict=True)
        ]
        saved(data / "checks.json", changes)
        print(name, "复核通过", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("evidence", type=Path)
    p.add_argument(
        "--infer", action="store_true", help="先对两组各八盘录像执行两版隔离推理"
    )
    phase = p.add_mutually_exclusive_group()
    phase.add_argument(
        "--final", action="store_true", help="最后一批，比较 V14 和 V15C"
    )
    phase.add_argument(
        "--recheck", action="store_true", help="第二批独立牌墙，比较 V14 和 V15B"
    )
    args = p.parse_args()
    current = "v15c" if args.final else "v15b" if args.recheck else "v15"
    if args.infer:
        for group in batches(args.root).values():
            for job in group:
                for sub, profile in observers(current):
                    pred = args.root / sub / job.name
                    if pred.exists():
                        require(
                            verify(job / "video.mp4", pred).get("profile") == profile,
                            "已有预测版本不符",
                        )
                    else:
                        predict(job / "video.mp4", pred, profile)
    score(args.root, args.output, args.evidence, current)
