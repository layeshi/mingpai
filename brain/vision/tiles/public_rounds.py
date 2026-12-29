"""Admission checks for V21. No automatic selection or rendering on import."""

import argparse
import gzip
import json
from pathlib import Path

from assessment import ROOT, read
from resume_rounds import reserve as earlier

GROUPS = (
    ("rounds", 3520000, tuple(range(8))),
    ("repeat", 3620000, tuple(range(8))),
    ("stress", 3720000, (0, 2, 5, 1)),
)


def reserve():
    previous = earlier()
    evidence = ROOT / "brain/evidence/vision-joint"
    previous.update(x["wall"] for x in read(evidence / "selection.json"))
    previous.add(read(evidence / "v19-pairs.json")["wall"])
    for subset in ("training", "development", "stills"):
        previous.update(read(evidence / ("v19-" + subset + ".json"))["walls"])
    if len(previous) < 306:
        raise ValueError("历史牌墙排除清单不完整")
    return previous


def check_selection(rows, previous):
    if [(r["group"], r["slot"]) for r in rows] != [
        (g, i) for g, _, slots in GROUPS for i in slots
    ]:
        raise ValueError("不允许缺盘或更换分组")
    walls = {r["wall"] for r in rows}
    if (
        walls & previous
        or len(walls) != len(rows)
        or len({r["clip"] for r in rows}) != len(rows)
    ):
        raise ValueError("出现历史牌墙、重复牌墙或重复原片")


def admission(recent, history):
    """Engineering criteria for spending rendering time, not an accuracy estimate."""
    why = []
    if recent["history"] or not history["history"]:
        raise ValueError("历史组与本轮开发组不能对调")
    for report, counts in ((recent, (72, 21)), (history, (453, 149))):
        for grp, n in zip(("regular", "stress"), counts, strict=True):
            auto = report[grp]["source"]
            if auto["plays"] != n:
                raise ValueError("必须保留全部真实弃牌")
            if (
                auto["wrong"]
                or auto["unsafe"]
                or auto["changed_after_report"]
                or auto["unverified"]
            ):
                why.append("存在错误比较、未暂停、过期建议或待核验动作")
            if auto["paired"]["lost"]:
                why.append("有原合格手退步")
            delta = report[grp].get("positions", {})
            if delta.get("lost_real", 0) or delta.get("added_extra", 0):
                why.append("逐帧核对发现漏牌或多记")
    selected = recent["regular"]
    auto = selected["source"]
    if (
        auto["valid"] < 30
        or auto["paired"]["gained_games"] < 3
        or auto["paired"]["without_best"] <= 0
    ):
        why.append("合格手数或跨盘净增益不足")
    if any(
        selected["seats"][k]["formed"] < n for k, n in (("1", 9), ("2", 6), ("3", 4))
    ):
        why.append("副露成组尚未达标")
    if selected["conflict"] or recent["stress"]["conflict"]:
        why.append("同种牌仍有超量")
    return why


def load_games(directory):
    with gzip.open(directory / "games.json.gz") as f:
        return json.load(f)


def assess(recent, history, reference):
    from public_audit import summary

    checked = []
    for directory, expected in ((recent, False), (history, True)):
        report = read(directory / "summary.json")
        games = load_games(directory)
        if report["history"] != expected or len({g["wall"] for g in games}) != (
            130 if expected else 20
        ):
            raise ValueError("开发集不完整")
        for group in ("regular", "stress"):
            actual = summary([g for g in games if g["group"] == group])
            if json.loads(json.dumps(actual)) != report[group]:
                raise ValueError("汇总与逐手档案不符")
        checked.append(report)
    if checked[0]["modes"] != checked[1]["modes"]:
        raise ValueError("对照组开关不同")
    why = admission(*checked)

    def formed(folder):
        return {
            (g["wall"], c["index"])
            for g in load_games(folder)
            if g["group"] == "regular"
            for c in g["calls"]
            if c["first"] is not None
        }

    if not formed(reference) <= formed(recent):
        why.append("未保留此前正确成组的事件")
    return why


def specialty(slot, plan):
    from turn_blind import challenge

    if slot in (1, 5):
        return challenge(slot, plan)
    viewer = plan["config"]["seat"]
    events = plan["events"]
    own = [e for e in events if e["action"] == "PLAY" and e["seat"] == viewer]
    if len(own) < 2:
        return None
    discarded = []
    for i, e in enumerate(events):
        if e["action"] == "PLAY":
            discarded.append(e)
            continue
        if e["action"] not in ("CHI", "PENG") or not discarded:
            continue
        source = discarded.pop()
        if (
            source != events[i - 1]
            or e["seat"] == viewer
            or e["end"] + 4 >= own[-1]["time"]
            or source["tiles"][0] not in e["tiles"]
        ):
            continue
        if slot == 0 and e["action"] == "PENG" and (e["seat"] - viewer) % 4 == 3:
            start = e["time"] + 0.6
            plan["glances"] = [
                [start, e["end"] + 0.3, 20, 54],
                [e["end"] + 0.45, e["end"] + 2.5, 30, -30],
            ]
            return plan
        if (
            slot == 2
            and discarded
            and discarded[-1]["code"] == source["code"]
            and discarded[-1]["seat"] != source["seat"]
        ):
            return plan
    return None


def prepare(root, recent, history, reference):
    from blind import digest
    from stay_rounds import choose, generate, wall_id
    from resume_blind import immutable
    from public_observer import ENABLED

    why = assess(recent, history, reference)
    if why:
        raise ValueError("、".join(why))
    if sorted(ENABLED) != read(recent / "summary.json")["modes"]:
        raise ValueError("试用开关与旧片核对不符")
    root.mkdir(parents=True, exist_ok=False)
    generate.FORMATS["evaluation"] = [1024, 576, 5]
    rows = []
    used = reserve()
    for group, start, slots in GROUPS:
        generate.JOBS = (root / group).resolve()
        generate.JOBS.mkdir()
        for index in slots:
            plan = choose(index, start, specialty if group == "stress" else None)
            wall = wall_id(plan["record"]["wall"])
            if wall in used:
                raise ValueError("新牌墙与已使用牌墙重复")
            used.add(wall)
            job = generate.create(plan, generate.window(plan, "evaluation", 0, 0))
            rows.append(
                dict(
                    group=group,
                    slot=index,
                    clip=job.name,
                    wall=wall,
                    plan=digest(job / "plan.json"),
                    settings=digest(job / "settings.json"),
                )
            )
    check_selection(rows, reserve())
    immutable(root / "selection.json", rows)


def render(root, group):
    from public_blind import guard
    from stay_rounds import generate

    for r in guard(root):
        if group and group != r["group"]:
            continue
        job = (root / r["group"] / r["clip"]).resolve()
        generate.JOBS = job.parent
        if read(job / "status.json")["state"] != "done":
            generate.render(job)
        if read(job / "status.json")["state"] != "done":
            raise RuntimeError(f"渲染未完成 {job.name}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("check", "prepare", "render"))
    p.add_argument(
        "--audits", nargs=3, type=Path, metavar=("RECENT", "HISTORY", "REFERENCE")
    )
    p.add_argument("--root", type=Path)
    p.add_argument("--group", choices=("rounds", "repeat", "stress"))
    args = p.parse_args()
    if args.mode != "check" and not args.root:
        p.error("缺少本次独立工作目录")
    if args.mode != "render" and not args.audits:
        p.error("缺少已开分开发结果的目录")
    if args.mode == "check":
        print(
            json.dumps(
                {"excluded": len(reserve()), "blocked": assess(*args.audits)},
                ensure_ascii=False,
            )
        )
    elif args.mode == "prepare":
        prepare(args.root, *args.audits)
    else:
        render(args.root, args.group)
