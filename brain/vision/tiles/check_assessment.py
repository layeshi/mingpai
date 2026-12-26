"""Cross-check V06 with the frozen V05 counters and package a portable review."""

import argparse
import json
import zipfile
from collections import Counter
from pathlib import Path

from assessment import combine, prior_walls, read, saved
from blind import digest, verify
from score_tracks import score_clip


def require(ok, why):
    if not ok:
        raise ValueError(why)


def crosscheck(job, pred, folder, r):
    sums = read(folder / "checksums.json")
    for base, group in ((job, "source"), (folder, "results")):
        for file, value in sums[group].items():
            require(value == digest(base / file), "校验值不符 " + file)
    receipt = verify(job / "video.mp4", pred)
    require(
        receipt == read(folder / "receipt.json")
        and receipt["input"] == digest(folder / "video.mp4"),
        "录像副本不一致",
    )
    v = r["vision"]["counts"]
    d = r["discards"]["counts"]
    s = r["state"]["counts"]
    prev = score_clip(job, pred / "tracks.jsonl")
    require(r["wall"] == prev["wall"], "牌墙不符")
    for field in (
        "frames",
        "adjacent",
        "kept",
        "transfers",
        "transfer_kept",
        "observable",
    ):
        require(v[field] == prev["metrics"][field], "V05 跟踪不一致 " + field)
    require(d["visible"] == prev["metrics"]["clear_discards"], "可见性分母不一致")
    require(
        v["clear"] == sum(v[k] for k in ("right", "wrong", "miss", "rejected")),
        "清晰牌面未完整分类",
    )
    require(d["total"] == d["visible"] + d["review"] + d["unseen"], "弃牌分母不一致")
    require(
        sum(n for k, n in d.items() if k.startswith("visible_")) == d["visible"],
        "可见弃牌未完整分类",
    )
    require(
        sum("pred" in row for row in r["discards"]["rows"]) == d["reported"],
        "多报项遗失",
    )
    if r["full"]:
        require(
            r["actions"]["PLAY"] == d["total"] and not d["clipped"], "整盘动作被截断"
        )
    with (folder / "cases.jsonl").open() as fp:
        cases = Counter(json.loads(line)["kind"] for line in fp)
    require(cases == r["categories"], "复查明细与统计不符")
    require(
        cases["state"] + s["exact"] == s["checkpoints"] == len(r["state"]["positions"]),
        "检查点明细不符",
    )
    for zone in ("hand", "river", "meld", "public"):
        require(
            s[zone + "_truth"] == s[zone + "_correct"] + s[zone + "_missing"],
            "张数不符 " + zone,
        )
    return {
        "seed": r["seed"],
        "wall": r["wall"],
        "rule": r["rule"],
        "input": receipt["input"],
        "output": receipt["output"],
        "scores": digest(folder / "report.json"),
        "frames": r["frames"],
        "cases": sum(cases.values()),
        "compared_with_v05": True,
    }


def package(jobs, predictions, report, archive):
    prior = prior_walls()
    reports = []
    verified = []
    for i in range(1, read(report / "summary.json")["games"] + 1):
        folder = report / str(i)
        r = read(folder / "report.json")
        clip = r["clip"]
        if not r["development"]:
            require(
                r["wall"] not in prior, "与历史录像或训练样本重合，请用开发回归模式"
            )
        reports.append(r)
        verified.append(crosscheck(jobs / clip, predictions / clip, folder, r))
    require(combine(reports) == read(report / "summary.json"), "汇总不一致")
    with zipfile.ZipFile(archive, "x") as z:
        for path in sorted(report.rglob("*")):
            if path.is_file():
                kind = (
                    zipfile.ZIP_STORED
                    if path.suffix == ".mp4"
                    else zipfile.ZIP_DEFLATED
                )
                z.write(
                    path,
                    Path(report.name) / path.relative_to(report),
                    compress_type=kind,
                )
    with zipfile.ZipFile(archive) as z:
        require(z.testzip() is None, "解压校验失败")
    return {
        "checks": verified,
        "prior_walls": len(prior),
        "overlap": len(prior & {r["wall"] for r in reports}),
        "archive_sha256": digest(archive),
        "index_sha256": digest(report / "index.html"),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("jobs", "predictions", "report", "archive", "checks"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    saved(args.checks, package(args.jobs, args.predictions, args.report, args.archive))
