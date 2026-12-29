"""Save a compact, reproducible record without redistributing the video cache."""

import argparse
import gzip
import json
import shutil
from collections import Counter
from pathlib import Path

from assessment import read, saved
from resume_blind import EVIDENCE, guard, verify
from resume_score import totals


def pack(name, data):
    raw = json.dumps(
        data, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode()
    (EVIDENCE / (name + ".json.gz")).write_bytes(gzip.compress(raw, mtime=0))


def evidence(folder, v20):
    games = read(folder / "games.json")
    if v20:
        assert len(games) == 130
        variants = ("baseline", "resume", "origin", "order")
        tracking = read(v20 / "summary.json")
        assert {g["seed"] for g in games} == {g["seed"] for g in tracking} and len(
            tracking
        ) == 130
        pack("dev-tracking", tracking)
        saved(EVIDENCE / "dev-tracking.json", tracking_report(tracking))
        tag = "dev"
    else:
        root = folder.parent
        manifest = read(folder / "predictions.json")
        assert (
            manifest
            == verify(root, guard(root))
            == read(root / "sealed-predictions.json")
        )
        assert len(games) == len(manifest["pairs"]) == 20
        for filename in ["predictions.json", "metrics.json"]:
            shutil.copyfile(folder / filename, EVIDENCE / filename)
        tag = "blind"
        variants = ("baseline", "resume", "v19", "joint")
    assert len({g["wall"] for g in games}) == len(games)
    summary = read(folder / "summary.json")
    for group in ("regular", "stress"):
        chosen = [g for g in games if g["group"] == group]
        for v in variants:
            assert totals(chosen, v).items() <= summary[group][v].items()
    saved(EVIDENCE / (tag + "-summary.json"), summary)
    pack(tag + "-games", games)
    pack(tag + "-stops", read(folder / "stops.json"))


def tracking_report(tracking):
    summary = {}
    for group in ("regular", "stress"):
        selected = [g for g in tracking if g["group"] == group]
        metrics = {k: Counter() for k in selected[0]["metrics"]}
        planes = Counter()
        for d in selected:
            for k, values in d["metrics"].items():
                metrics[k].update(values)
            planes.update(d["planes"])
        summary[group] = {
            "games": len(selected),
            "metrics": metrics,
            "planes": planes,
            "frames": sum(d["audit"]["frames"] for d in selected),
            "registered": sum(d["audit"]["plane_frames"] for d in selected),
            "changed": sum(d["changed"] for d in selected),
            "audit_ok": all(d["audit"]["ok"] and d["after"]["ok"] for d in selected),
            "evidence": [
                dict(e, seed=d["seed"]) for d in selected for e in d["evidence"]
            ],
        }
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument(
        "--v20", type=Path, help="V20 history folder for the archived development run"
    )
    evidence(**vars(p.parse_args()))
