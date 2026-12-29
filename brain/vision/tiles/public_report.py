"""Export compact V21 results only from a fully sealed, verified holdout."""

import argparse
import csv
import gzip
import json
from pathlib import Path
from assessment import read, saved
from blind import digest
from public_audit import observations, changed_positions, call_results
from public_blind import verify, grade, NAMES
from public_detail import candidates
from public_evidence import ARCHIVE, packed
from resume_score import first_gap


def diagnostics(root, game):
    """Read already-scored, sealed snapshots. Never recompute a prediction."""
    files = root / "sealed" / game["clip"]
    job = root / game["batch"] / game["clip"]
    result = {key: game[key] for key in ("clip", "seed", "group", "viewer", "rule")}
    previous = None
    for name in ("control", "candidate"):
        with gzip.open(files / (name + ".json.gz")) as f:
            book = json.load(f)
        with gzip.open(files / (name + ".tracks.gz")) as f:
            _, states, _, packs, conflicts = observations(f.read(), ())
        result[name] = dict(
            steps=candidates(job, book, states, game, name),
            calls=call_results(job, game, packs),
            conflicts=conflicts,
        )
        if previous is not None:
            changes = {
                i: (a, b)
                for i, (a, b) in enumerate(zip(previous, states, strict=True))
                if a != b
            }
            result["positions"] = changed_positions(job, game["viewer"], changes)
        previous = states
    return result


def render_receipts(root, storage, predictions):
    """Check the renderer handoff separately from the frozen scoring inputs."""
    selection = {r["clip"]: r for r in read(root / "selection.json")}
    inputs = {r["clip"]: r for r in predictions}
    freeze = digest(root / "freeze.json")
    staged = {p.parent.name for p in storage.glob("*/checked.json")}
    submitted = {p.stem for p in storage.glob("*.submit")}
    if not submitted <= staged or not staged <= selection.keys():
        raise ValueError("渲染交接记录缺失或不在选样清单内")
    checked = []
    for clip in sorted(staged):
        path = storage / clip
        note, receipt = read(path / "checked.json"), read(path / "receipt.json")
        row = selection[clip]
        original = inputs[clip]
        spec = read(root / row["group"] / clip / "settings.json")
        n = spec["frames"]
        if (
            note["freeze"] != freeze
            or any(
                note[k] != row[k] for k in ("clip", "plan", "settings", "slot", "group")
            )
            or note["render"] != receipt
            or receipt["clip"] != clip
            or receipt["outputs"]
            != {
                "video.mp4": original["input"],
                "frames.jsonl": original["labels"]["frames.jsonl"],
            }
            or note["validated"] != {"frames": n, "tiles": n * 108, "wall_faces": 0}
        ):
            raise ValueError("渲染交接记录与冻结任务或预测输入不一致")
        checked.append(note)
    return checked


def archive(root):
    predictions = verify(root)
    if predictions != read(root / "predictions.json"):
        raise ValueError("留出组收据有变化")
    transfers = render_receipts(root, root.parent / "mini", predictions)
    grade(root)
    dest = ARCHIVE / "holdout"
    dest.mkdir(parents=True, exist_ok=True)
    games = read(root / "scored-games.json")
    report = read(root / "scored-summary.json")
    packed(dest / "games.json.gz", games)
    details = [diagnostics(root, g) for g in games]
    if predictions != verify(root):
        raise ValueError("导出诊断期间封存文件有变化")
    packed(dest / "diagnostics.json.gz", details)
    saved(dest / "render-receipts.json", transfers)
    for name in ("selection", "freeze", "admission", "predictions", "scored-summary"):
        file = name + ".json"
        (dest / file).write_bytes((root / file).read_bytes())
    fields = ["批次", "盘号", "规则", "机位", "出牌前末帧", "实际出牌"]
    for name in NAMES:
        fields.extend([name + "状态", name + "取证", name + "报出", name + "阻塞"])
    with (dest / "turns.csv").open("w", encoding="utf-8-sig", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(fields)
        for g in games:
            for t in g["turns"]:
                line = [
                    g["batch"],
                    g["seed"],
                    g["rule"] + "-v1",
                    g["viewer"],
                    t["frame"],
                    t["actual"],
                ]
                for name in NAMES:
                    r = t[name]
                    line.extend(
                        [
                            "合格" if r["ok"] else r["status"],
                            r["source"],
                            r["reported"],
                            r["blocked"],
                        ]
                    )
                out.writerow(line)
    saved(
        dest / "scenarios.json",
        [
            dict(seed=g["seed"], **g["scenario"])
            for g in games
            if g["group"] == "stress"
        ],
    )
    saved(dest / "gaps.json", [first_gap(g, "candidate") for g in games])
    saved(
        dest / "files.json",
        {
            p.name: digest(p)
            for p in sorted(dest.iterdir())
            if p.name != "files.json" and p.suffix in (".csv", ".gz", ".json")
        },
    )
    for group in ("rounds", "repeat", "regular", "stress"):
        result = report[group]
        print(
            group,
            {
                k: [
                    result[k][n]
                    for n in (
                        "valid",
                        "plays",
                        "wrong",
                        "unsafe",
                        "changed_after_report",
                    )
                ]
                for k in NAMES
            },
            result["paired"],
            flush=True,
        )
    print("automatic_target_met", report["automatic_target_met"])
    print(json.dumps(read(dest / "scenarios.json"), ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    archive(parser.parse_args().root)
