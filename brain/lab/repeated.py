"""Recalculate all disjoint development groups of a nominated configuration."""

import json
from paired_screens import compare
from train_regional import ROOT


def refresh(root, rule):
    anchor = json.loads(
        (root / ("joint-test-" + rule) / "comparison.json").read_text()
    )["items"][0]
    selected = []
    for path in sorted(root.glob("*/comparison.json")):
        obj = json.loads(path.read_text())
        if obj["rule"] != rule or anchor not in obj["items"]:
            continue
        if not obj.get("tables") or not (path.parent / "recheck.json").is_file():
            raise ValueError(f"Unverified group {path.parent.name}")
        if obj["items"].count(anchor) != 1:
            raise ValueError("duplicate")
        selected.append((obj["first"], path.parent.name, obj["items"].index(anchor)))
    print(rule, selected, flush=True)
    compare(
        root,
        [(name, i) for _, name, i in sorted(selected)],
        root / (rule + "-repeated.json"),
        rule,
    )


def refresh_report(root):
    report = root / "README.md"
    original = report.read_text()
    text = original
    lines = text.splitlines(keepends=True)
    entries = {}
    for rule in ("cs", "sc"):
        data = json.loads((root / (rule + "-repeated.json")).read_text())
        if not data["development_only"] or data["rule"] != rule:
            raise ValueError("not development data")
        entries[rule] = data
        net, win, deal, cost, high = data["candidate"][:5]
        label = f"]({rule}-repeated.json) |"
        indexes = [i for i, line in enumerate(lines) if label in line]
        if len(indexes) != 1:
            raise RuntimeError("cannot locate report row")
        i = indexes[0]
        lines[i] = (
            lines[i].split(label)[0]
            + label
            + (
                f" {data['games']:,} | {data['B13'][0]:.5f} | {data['B14'][0]:.5f} | {net:.5f} | "
                f"{data['relative']:+.2%} | {win:.2%} | {deal:.2%} | {high:.2%} |\n"
            )
        )
    text = "".join(lines)
    start = text.index("指定上述四川组合")
    end = text.index("## 四川开局", start)
    header = "指定上述四川组合第 4 个和长沙分歧第 1 个候选，按 24 个参数精确匹配，合并有原始表的全部同配置复测。"
    for rule, name in [("sc", "四川"), ("cs", "长沙")]:
        d = entries[rule]
        lo, hi = d["unadjusted_development_ci"]["relative"]
        gap = d["candidate"][2] - d["B13"][2]
        header += (
            f"{name}合并 {len(d['parts'])} 批，放铳率比 B13 {'低' if gap < 0 else '高'} {abs(gap) * 100:.2f} 个百分点，"
            f"每盘放铳支出从 {d['B13'][3]:.5f} 变为 {d['candidate'][3]:.5f}。相对 B14 的净分增益区间为 {lo:.2%}–{hi:.2%}。"
        )
    header += "区间按整墙配对重采样 5,000 次取中间 95%，仅描述开发成绩波动，未校正选模影响。下文为历次开发时点记录。"
    if report.read_text() != original:
        raise RuntimeError("report header changed")
    report.write_text(text[:start] + header + "\n\n" + text[end:])


if __name__ == "__main__":
    root = ROOT / "evidence/b15"
    for rule in ["sc", "cs"]:
        refresh(root, rule)
    refresh_report(root)
