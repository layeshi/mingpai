"""Paired comparison of two already scored runs on identical studio footage."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median

from action_audit import delivery
from assessment import combine, read
from blind import digest, profiles_from
from claim_audit import scores

METRICS = (
    ("清晰牌背识别", "vision", "back_detected", "backs"),
    ("清晰正面读对", "vision", "right", "clear"),
    ("区域与座位均正确", "vision", "located", "zones"),
    ("跨区后保持原编号", "vision", "transfer_kept", "transfers"),
    ("遮挡后重现首帧接续", "vision", "occluded_resumed", "occluded_returns"),
    ("可见弃牌记对", "discards", "visible_correct", "visible"),
    ("报出的弃牌中经核实正确", "discards", "visible_correct", "reported"),
    ("四家牌河完全正确", "state", "river_exact", "river_points"),
    ("四家副露完全正确", "state", "meld_exact", "meld_points"),
    ("公开局面完全正确", "state", "public_exact", "public_points"),
    ("本人手牌完全正确", "state", "hand_exact", "hand_points"),
    ("手牌与公开局面同时全对", "state", "exact", "checkpoints"),
)


DELIVERY = ("实际报出时仍在窗口内且记对", "at_report", "visible_correct", "visible")


IDENTITY = (
    ("被吃碰的牌在两区保持原编号", "claims", "linked", "calls"),
    ("记忆中各牌种均未超过四张", "claims", "consistent", "frames"),
)


CLAIMS = (
    ("吃碰杠后原牌河未多留该牌", "claims", "no_extra", "calls"),
    ("吃碰杠后该组副露齐全", "claims", "complete", "calls"),
    ("原牌河未多留且副露齐全", "claims", "both", "calls"),
    ("换三张后本人手牌全对", "claims", "hand_exact", "exchanges"),
)


def report_times(report):
    """Index signed delivery offsets by physical throw within this wall."""
    times = {}
    for item in report["discards"]["rows"]:
        if item["outcome"] != "correct" or item["visibility"] != "visible":
            continue
        ref = item["ref"]
        key = (ref["id"], ref["time"], ref["seat"], ref["code"])
        if key in times:
            raise ValueError("重复的落牌基准")
        times[key] = round(item["pred"]["reported_ms"] - 1000 * ref["time"], 3)
    return times


def paired_times(old, new):
    return [(ms, new[key]) for key, ms in old.items() if key in new]


def timing_note(pairs, profiles=("v10", "v11")):
    older, newer = map(str.upper, profiles)
    if not pairs:
        return "两版没有共同记对的清晰弃牌，无法对照报出时间。"
    a, b = zip(*pairs, strict=True)
    earlier = sum(y < x for x, y in pairs)
    same = sum(y == x for x, y in pairs)
    return (
        f"两版共同记对 {len(pairs)} 次清晰弃牌。报出与落牌的录像时间差中位数为 "
        f"{older} {median(a):.0f} 毫秒、{newer} {median(b):.0f} 毫秒。"
        f"{newer} 提前 {earlier} 次，持平 {same} 次，推迟 {len(pairs) - earlier - same} 次。"
    )


def extract(root, profile, timing=False, claims=False, identity=False):
    total = read(root / "summary.json")
    games = {}
    reports = []
    for i in range(1, total["games"] + 1):
        path = root / str(i)
        report = read(path / "report.json")
        receipt = read(path / "receipt.json")
        hashes = read(path / "checksums.json")
        if (
            receipt.get("profile", "v06") != profile
            or digest(path / "video.mp4") != receipt["input"]
            or any(
                digest(path / name) != hashes["results"][name]
                for name in (
                    "report.json",
                    "receipt.json",
                    "cases.jsonl",
                    "ledger.jsonl",
                )
            )
        ):
            raise ValueError("文件或版本校验失败")
        key = report["wall"]
        if key in games or not report["full"] or report["development"]:
            raise ValueError("比对需不同牌墙的独立整盘")
        reports.append(report)
        games[key] = {
            "rule": report["rule"],
            "seed": report["seed"],
            "video": receipt["input"],
            "source": hashes["source"],
            "frames": report["frames"],
            "metrics": {
                group: report[group]["counts"]
                for group in ("vision", "discards", "state")
            },
        }
        if claims:
            games[key]["metrics"]["claims"] = scores(report)
            if identity:
                games[key]["metrics"]["claims"].update(
                    linked=sum(c["identity_linked"] for c in report["state"]["claims"]),
                    consistent=report["frames"]
                    - report["state"]["counts"].get("conflict_frames", 0),
                    frames=report["frames"],
                )
        if timing:
            if profile in profiles_from("v10"):
                games[key]["times"] = report_times(report)
            with (path / "ledger.jsonl").open() as fp:
                games[key]["metrics"]["at_report"] = delivery(
                    report, map(json.loads, fp)
                )["at_report"]
    if total != combine(reports):
        raise ValueError("汇总与逐盘结果不符")
    if timing:
        actual = Counter()
        for game in games.values():
            actual.update(game["metrics"]["at_report"])
        total["at_report"] = actual
    if claims:
        aggregate = Counter()
        for game in games.values():
            aggregate.update(game["metrics"]["claims"])
        total["claims"] = aggregate
    return total, games


def pair(root, profiles=("v06", "v07"), baseline="baseline"):
    timing = profiles[1] in profiles_from("v08")
    claims = profiles[1] in profiles_from("v09")
    a, old = extract(
        root / baseline,
        profiles[0],
        timing,
        claims,
        profiles[1] in profiles_from("v10"),
    )
    b, new = extract(
        root / "current",
        profiles[1],
        timing,
        claims,
        profiles[1] in profiles_from("v10"),
    )
    if old.keys() != new.keys():
        raise ValueError("牌墙不对应")
    out = [
        {"title": "两盘合计" if len(new) == 2 else "全部合计", "older": a, "newer": b}
    ]
    comparisons = []
    for key, r in sorted(new.items(), key=lambda item: item[1]["rule"]):
        s = old[key]
        if any(s[k] != r[k] for k in ("video", "source", "frames", "seed", "rule")):
            raise ValueError("画面或答案不一致")
        title = {"cs": "长沙经典", "sc": "四川血战"}[r["rule"]]
        out.append(
            {
                "title": f"{title} · {int(r['seed'])}",
                "older": s["metrics"],
                "newer": r["metrics"],
            }
        )
        if profiles[1] in profiles_from("v11"):
            pairs = paired_times(s["times"], r["times"])
            out[-1]["timing"] = timing_note(pairs, profiles)
            comparisons.extend(pairs)
    if profiles[1] in profiles_from("v11"):
        out[0]["timing"] = timing_note(comparisons, profiles)
    return out


def render(root, profiles=("v06", "v07"), *, previous=False):
    baseline = "previous" if previous else "baseline"
    data = pair(root, profiles, baseline)
    metrics = list(METRICS)
    if profiles[1] in profiles_from("v08"):
        metrics.insert(6, DELIVERY)
    if profiles[1] in profiles_from("v09"):
        if profiles[1] in profiles_from("v10"):
            metrics.extend(IDENTITY)
        metrics.extend(CLAIMS)
    payload = json.dumps(
        {"metrics": metrics, "runs": data}, ensure_ascii=False, separators=(",", ":")
    ).replace("<", "\\u003c")
    page = Path(__file__).with_name("compare.html").read_text()
    page = page.replace("V07", profiles[1].upper()).replace("V06", profiles[0].upper())
    if profiles[1] in profiles_from("v08"):
        page = page.replace(
            "<footer>",
            """<footer>
        <p>可见弃牌按首次判断时刻计分。下一行改用实际报出帧的录像时间，两行都要求座位和牌名正确，时间与落牌相差不超过 1.5 秒。等待确认会带来延迟。</p>""",
        )
    if profiles[1] in profiles_from("v09"):
        page = page.replace(
            "<footer>",
            """<footer>
        <p>末四行只核对动作落定后的第一个检查点。原牌河未多留也可能是之前没看到这张牌。副露齐全按本次涉及的牌种逐一核对累计张数。没有对应动作时显示横线。</p>""",
        )
    if profiles[1] in profiles_from("v10"):
        page = page.replace(
            "<footer>",
            """<footer>
        <p>两区编号按同一实体在牌河、副露中最近一次匹配的记录核对。未超量按帧统计，少记也可能符合这一条件，请结合局面全对率查看。</p>""",
        )
    if profiles[1] in profiles_from("v11"):
        page = page.replace(
            'el("errors").replaceChildren(',
            'el("errors").replaceChildren(make("strong",r.timing),',
        )
    if previous:
        page = page.replace('href="baseline/index.html"', 'href="previous/index.html"')
    target = "previous.html" if previous else "index.html"
    (root / target).write_text(page.replace("PAIRED_DATA", payload))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    versions = p.add_mutually_exclusive_group()
    versions.add_argument("--v08", action="store_true")
    versions.add_argument("--v09", action="store_true")
    versions.add_argument("--v17", action="store_true")
    versions.add_argument("--v16", action="store_true")
    versions.add_argument("--v15c", action="store_true")
    versions.add_argument("--v15b", action="store_true")
    versions.add_argument("--v15", action="store_true")
    versions.add_argument("--v14", action="store_true")
    versions.add_argument("--v13", action="store_true")
    versions.add_argument("--v12", action="store_true")
    versions.add_argument("--v11", action="store_true")
    versions.add_argument("--v10", action="store_true")
    args = p.parse_args()
    render(
        args.folder,
        ("v14", "v17")
        if args.v17
        else ("v14", "v16")
        if args.v16
        else ("v14", "v15c")
        if args.v15c
        else ("v14", "v15b")
        if args.v15b
        else ("v14", "v15")
        if args.v15
        else ("v13", "v14")
        if args.v14
        else ("v12", "v13")
        if args.v13
        else ("v11", "v12")
        if args.v12
        else ("v10", "v11")
        if args.v11
        else ("v09", "v10")
        if args.v10
        else ("v08", "v09")
        if args.v09
        else ("v07", "v08")
        if args.v08
        else ("v06", "v07"),
    )
