"""Verify that tracks only count currently visible objects, then package pixel-only samples."""

import argparse
import hashlib
import json
import zipfile
from collections import Counter
from pathlib import Path

from dataset import wall_id
from evaluate import match


def check(root, predictions, report, archive):
    scores = json.loads(report.read_text())
    totals = Counter()
    with zipfile.ZipFile(archive, "w") as z:
        for video in sorted(root.glob("*/video.mp4")):
            key = video.parent.name
            wall = json.loads((video.parent / "record.json").read_text())["wall"]
            if wall_id(wall) != scores["clips"][key]["wall"]:
                raise ValueError("牌墙不符")
            path = predictions / (key + ".jsonl")
            z.write(video, "video/" + key + ".mp4")
            z.write(
                path, "predictions/" + path.name, compress_type=zipfile.ZIP_DEFLATED
            )
            played = set()
            with path.open() as fp, (video.parent / "frames.jsonl").open() as lab:
                for i, (p, q) in enumerate(zip(fp, lab, strict=True)):
                    row = json.loads(p)
                    answer = json.loads(q)
                    assert row["frame"] == answer["frame"] == i
                    items = row["tiles"]
                    assert len(items) == len({t["id"] for t in items})
                    assert all(
                        not t["code"]
                        for t in items
                        if t["surface"] == "back"
                        or (t["zone"] == "hand" and t["seat"] != 0)
                    )
                    for group in row["groups"]:
                        assert group["visible"] == len(set(group["ids"]))
                        assert group["known"] == sum(group["codes"].values())
                    assert sorted(t["id"] for t in items) == sorted(
                        k for g in row["groups"] for k in g["ids"]
                    )
                    for change in row["changes"]:
                        if change["kind"] == "discard":
                            assert change["id"] not in played
                            played.add(change["id"])
                    truth = [
                        dict(t, quad=t["quad_px"])
                        for t in answer["tiles"]
                        if t["visible"] and t["surface"] != "edge"
                    ]
                    pairs = match(truth, items)
                    unused = [o for j, o in enumerate(items) if j not in pairs.values()]
                    totals["extra_matching_same_truth"] += len(
                        match([truth[k] for k in pairs], unused)
                    )
                    totals["unmatched"] += len(unused)
                    totals["unmatched_named"] += sum(bool(t["code"]) for t in unused)
                    totals["overlap_suppressed"] += row["overlap_suppressed"]
                    totals["region_conflicts"] += sum(
                        bool(t.get("region_conflict")) for t in items
                    )
                    totals["frames"] += 1
        z.write(report, "report.json", compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
    assert totals["frames"] == scores["metrics"]["frames"] and totals["frames"] > 0
    return dict(totals, archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for a in ("root", "predictions", "report", "archive"):
        p.add_argument(a, type=Path)
    print(json.dumps(check(**vars(p.parse_args())), indent=2))
