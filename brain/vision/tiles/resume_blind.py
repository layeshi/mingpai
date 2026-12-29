"""One joint blind round. Freeze, predict each finished video, seal the entire batch, then score."""

import argparse
import gzip
import json
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

from assessment import ROOT, read, saved
from blind import HOME, PROFILES, digest
from lesson import BINARY
from recovery_report import require
from replay_score import bag, score_observed
from resume_rounds import validate
from resume_score import report, score, totals
from v20_history import evaluate

EVIDENCE = ROOT / "brain/evidence/vision-joint"
RUNTIME = (
    *PROFILES["v182"][1],
    "joint_predict.py",
    "v19.py",
    "weights/v19/faces.onnx",
    "resume_hand.py",
    "v20.py",
    "v20_metrics.py",
    "v20_fusion.py",
    "v20_replay.py",
    "resume_stream.cjs",
    *(
        f"web/{name}.js"
        for name in (
            "practice",
            "replay",
            "turn_order",
            "continuity",
            "continuity_recheck",
            "resume",
        )
    ),
)
VISIONS = ("v183", "v19")
BRANCHES = {
    "v183": {"baseline": "baseline", "resume": "resume"},
    "v19": {"baseline": "v19", "resume": "joint"},
}
VARIANTS = tuple(k for branches in BRANCHES.values() for k in branches.values())
OUTPUTS = tuple(
    v + "." + k + ".gz" for v in VISIONS for k in ("tracks", "books", "estimates")
)


def locked():
    files = [HOME / f for f in RUNTIME]
    files += [
        HOME / (f + ".py")
        for f in (
            "resume_blind",
            "resume_score",
            "resume_rounds",
            "replay_score",
            "v20_history",
            "assessment",
            "round_metrics",
            "lesson",
            "dataset",
            "discards",
            "blind",
            "stay_rounds",
            "continuity_rounds",
            "turn_blind",
            "recovery_report",
            "joint_observer",
        )
    ]
    files += [
        ROOT / "brain/virtual" / (f + ".py")
        for f in (
            "generate",
            "plan",
            "trajectory",
            "shoot",
            "people",
            "labels",
            "scene",
            "audit",
            "motion",
        )
    ]
    files += [
        BINARY,
        HOME / "lesson.cpp",
        ROOT / "src/base.py",
        ROOT / ".scratch/vision-resume/validation.md",
        EVIDENCE / "selection.json",
    ]
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted(set(files))}


def immutable(path, value):
    if not path.exists():
        with path.open("x") as f:
            json.dump(value, f, ensure_ascii=False, allow_nan=False, indent=2)
            f.write("\n")
    require(read(path) == value, f"封存记录改变 {path.name}")


def freeze(root):
    require(not (root / "sealed").exists(), "已有预测，不能重新冻结")
    validate(root)
    require(
        read(root / "selection.json") == read(EVIDENCE / "selection.json"), "选样不符"
    )
    immutable(EVIDENCE / "freeze.json", locked())


def guard(root):
    require(
        read(EVIDENCE / "freeze.json") == locked(), "代码、模型、计分器或选样发生改变"
    )
    require(
        read(root / "selection.json") == read(EVIDENCE / "selection.json"),
        "选样发生改变",
    )
    return validate(root)


def isolate(video, folder):
    """The prediction subprocess can only see a neutral filename and inference files in its cwd."""
    with tempfile.TemporaryDirectory() as temp:
        base = Path(temp)
        for name in RUNTIME:
            dest = base / name
            dest.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(HOME / name, dest)
            require(digest(dest) == digest(HOME / name), "预测程序复制失败")
        shutil.copyfile(video, base / "clip.mp4")
        require(digest(video) == digest(base / "clip.mp4"), "录像复制失败")
        subprocess.run(
            [sys.executable, "-B", "-E", "joint_predict.py"], check=True, cwd=base
        )
        for name in OUTPUTS:
            shutil.copyfile(base / name, folder / name)


def receipt(job, folder):
    return {
        "clip": job.name,
        "input": digest(job / "video.mp4"),
        "labels": {
            k: digest(job / k) for k in ("frames.jsonl", "record.json", "events.json")
        },
        "predictions": {k: digest(folder / k) for k in OUTPUTS},
        "freeze": digest(EVIDENCE / "freeze.json"),
    }


def seal(root, row, run):
    job = root / row["group"] / row["clip"]
    require(read(job / "status.json")["state"] == "done", "渲染未完成")
    folder = root / "sealed" / job.name
    if run and not folder.exists():
        guard(root)
        folder.parent.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
            dest = Path(tmp) / "output"
            dest.mkdir()
            isolate(job / "video.mp4", dest)
            guard(root)
            saved(dest / "receipt.json", receipt(job, dest))
            dest.rename(folder)
    proof = receipt(job, folder)
    require(read(folder / "receipt.json") == proof, "预测文件校验失败")
    return proof


def verify(root, rows):
    pairs = [seal(root, row, False) for row in rows]
    for key in ["input", *OUTPUTS]:
        require(
            len(
                {p["input"] if key == "input" else p["predictions"][key] for p in pairs}
            )
            == len(rows),
            "发现重复输入或输出",
        )
    return {
        "selection": digest(root / "selection.json"),
        "freeze": digest(EVIDENCE / "freeze.json"),
        "previous": 285,
        "overlap": [],
        "pairs": pairs,
    }


def predict(root, watch):
    rows = guard(root)
    pending = list(rows)
    while pending:
        for row in list(pending):
            status = read(root / row["group"] / row["clip"] / "status.json")
            require(status["state"] not in ("failed", "paused"), "摄影台异常或已暂停")
            if status["state"] != "done":
                continue
            print(time.ctime(), "predict", row["clip"], flush=True)
            seal(root, row, True)
            pending.remove(row)
            print(time.ctime(), "sealed", len(rows) - len(pending), flush=True)
        if pending:
            require(watch, "尚有录像未完成，请用 --watch")
            time.sleep(12)
    immutable(root / "sealed-predictions.json", verify(root, guard(root)))
    print(time.ctime(), "verified", len(rows), flush=True)


def unpack(path):
    with gzip.open(path) as src:
        return json.load(src)


def grade(job, folder, group):
    output = {}
    hints = {}
    for version, mapping in BRANCHES.items():
        data = unpack(folder / (version + ".books.gz"))
        hints[version] = data["hints"]
        for book, k in mapping.items():
            value = data["books"][book]
            require(
                all(
                    set(p["candidates"]) == {"", "W", "B", "T"} for p in value["plays"]
                ),
                "缺少规则分支",
            )
            output[k] = value
    g = score(job, output)
    rule = g["rule"]
    g.update(
        batch=group,
        group="stress" if group == "stress" else "regular",
        hints=hints,
        vision={},
        tracking={},
    )
    for version, mapping in BRANCHES.items():
        states = []
        conflict = 0
        emitted = []
        with gzip.open(folder / (version + ".tracks.gz")) as src:
            for n, line in enumerate(src):
                row = json.loads(line)
                require(
                    row["frame"] == n and row["t_ms"] == n * 200, "录像和观测时间错位"
                )
                m = row["memory"]
                items = m["items"]
                require(
                    len({t["id"] for t in items}) == len(items)
                    and all(t["frame"] <= n and t["ms"] <= row["t_ms"] for t in items),
                    "重复编号或使用后续证据",
                )
                states.append(bag(items))
                conflict += m["conflict"]
                for e in row["changes"]:
                    if e["kind"] == "discard":
                        require(e["reported_ms"] == row["t_ms"], "报出时间不符")
                        emitted.append(
                            dict(e, segment=row["segment"], t_ms=row["t_ms"])
                        )
        for k in mapping.values():
            data = output[k]
            records = [{"frame": r["frame"], k: r[rule]} for r in data["records"]]
            obs = ({k: states}, {k: conflict}, emitted, records, data["plays"])
            ref = score_observed(job, group, False, obs, (k,))
            stats = ref["stats"][k]
            g["vision"][k] = stats
            require(
                len(states) == len(records) and ref["wall"] == g["wall"], "检查点不匹配"
            )
            require(
                stats["unmatched"] == g[k]["extras"]
                and stats["wrong"]
                == sum(t[k]["wrong"] for t in g["turns"]) + g[k]["wrong_extra"],
                "多报或错误计数不一致",
            )
            for a, b in zip(g["turns"], ref["turns"], strict=True):
                require(
                    a[k]["ok"] == (b.get("wrong") == 0)
                    and a[k]["unsafe"] == bool(b[k + "_unsafe"]),
                    "核对结果不一致",
                )
        estimate = unpack(folder / (version + ".estimates.gz"))
        metrics = evaluate(job, estimate, states)
        evidence = [
            x
            for r in estimate["fusion"]
            for x in r["warnings"] + r["proposals"]
            if x["frame"] == r["frame"]
        ]
        g["tracking"][version] = {
            **{k: estimate[k] for k in ("audit", "after", "planes", "changed")},
            "metrics": metrics,
            "evidence": evidence,
        }
    return g


def summarize(games):
    result = {}
    for area in ("regular", "stress", "rounds", "repeat", "cs", "sc"):
        group = [
            g
            for g in games
            if area in (g["group"], g["batch"])
            or (g["group"] == "regular" and area == g["rule"])
        ]
        if not group:
            continue
        row = result[area] = {
            "policy": {v: totals(group, v) for v in VARIANTS},
            "vision": {},
            "tracking": {},
        }
        for v in VARIANTS:
            c = Counter()
            for g in group:
                c.update(g["vision"][v])
            row["vision"][v] = c
        for v in VISIONS:
            estimates = [g["tracking"][v] for g in group]
            metrics = {k: Counter() for k in estimates[0]["metrics"]}
            for d in estimates:
                for k, values in d["metrics"].items():
                    metrics[k].update(values)
            row["tracking"][v] = {
                "metrics": metrics,
                "frames": sum(d["audit"]["frames"] for d in estimates),
                "changed": sum(d["changed"] for d in estimates),
                "registered": sum(d["audit"]["plane_frames"] for d in estimates),
                "audit_ok": all(
                    d["audit"]["ok"] and d["after"]["ok"] for d in estimates
                ),
                "evidence": Counter(
                    e["kind"] for d in estimates for e in d["evidence"]
                ),
            }
    return result


def score_all(root, out):
    rows = guard(root)
    proof = read(root / "sealed-predictions.json")
    require(proof == verify(root, rows), "封存记录不符")
    games = []
    for row in rows:
        clip = row["clip"]
        g = grade(root / row["group"] / clip, root / "sealed" / clip, row["group"])
        require(
            g["wall"] == row["wall"]
            and 2 * g["viewer"] + (g["rule"] == "sc") == row["slot"],
            "录像错位",
        )
        games.append(g)
    guard(root)
    out.mkdir(parents=True, exist_ok=True)
    report(games, VARIANTS, out)
    saved(out / "metrics.json", summarize(games))
    saved(out / "predictions.json", proof)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("freeze", "predict", "verify", "score"))
    p.add_argument("root", type=Path)
    p.add_argument("--watch", action="store_true")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.mode == "freeze":
        freeze(a.root)
    elif a.mode == "predict":
        predict(a.root, a.watch)
    elif a.mode == "verify":
        require(
            verify(a.root, guard(a.root)) == read(a.root / "sealed-predictions.json"),
            "封存校验失败",
        )
    else:
        score_all(a.root, a.out or a.root / "results")
