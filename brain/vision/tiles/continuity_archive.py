"""Additional historical check. Replay all 24 old V16 observations through the locked revisions."""

import argparse
import gzip
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from assessment import ROOT, saved
from blind import digest
from continuity_blind import STUDY
from continuity_score import predict, report, score
from recovery_report import checked, guard, jobs, require
from verification import Verification


def verify_rows(stream):
    reviewer = Verification()
    previous = None
    for line in stream:
        row = json.loads(line)
        if row.get("duplicate"):
            require(previous is not None, "录像首帧重复")
            row = {
                **previous,
                "frame": row["frame"],
                "reset": False,
                "duplicate": True,
                "changes": [],
                "reviews": [],
                "memory": {**previous["memory"], "updates": []},
            }
        else:
            row = previous = reviewer.step(row)
        yield json.dumps(row, separators=(",", ":")).encode()


def historical(root, out, study=STUDY):
    guard(study)
    pairs = []
    games = []
    with TemporaryDirectory() as tmp:
        cache = Path(tmp)
        for group, folders in jobs(root).items():
            for folder in folders:
                src = root / "sealed/current" / folder.name
                receipt = checked(folder / "video.mp4", src, "v16")
                with gzip.open(src / "tracks.jsonl.gz") as stream:
                    signals = predict(verify_rows(stream), legacy=True)
                raw = cache / (folder.name + ".json")
                saved(raw, signals)
                pairs.append(
                    {
                        "group": group,
                        "clip": folder.name,
                        "video": receipt["input"],
                        "observation": receipt["output"],
                        "replay": digest(raw),
                    }
                )
        guard(study)
        for pair in pairs:
            clip = pair["clip"]
            original = root / pair["group"] / clip
            job = cache / clip
            job.mkdir()
            for name in ("plan.json", "settings.json", "events.json", "record.json"):
                (job / name).symlink_to((original / name).resolve())
            with (
                gzip.open(original / "frames.jsonl.gz") as f,
                (job / "frames.jsonl").open("wb") as dst,
            ):
                shutil.copyfileobj(f, dst)
            raw = cache / (clip + ".json")
            require(digest(raw) == pair["replay"], "附加回归预测变化")
            games.append(score(job, pair["group"], json.loads(raw.read_text())))
        require(len({g["wall"] for g in games}) == 24, "重复牌墙")
        report(out, games)
        saved(out / "inputs.json", pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--root", type=Path, default=ROOT / "build/v16")
    historical(**vars(parser.parse_args()))
