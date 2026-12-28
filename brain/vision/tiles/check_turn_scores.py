"""Recheck the published V18.2 scores against local sealed observations, without rendering."""

import argparse
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from assessment import ROOT, read
from blind import digest
from recovery_report import checked, require
from turn_score import predict, report, score

ARCHIVE = ROOT / "brain/evidence/vision-turn-order"


def check(root, batch):
    target = ARCHIVE / "revision" / batch
    study = target if batch == "new" else ARCHIVE / "new"
    slots = read(study / "selection.json")
    proof = read(study / "predictions.json")
    require(read(root / "sealed-predictions.json") == proof, "封存清单与归档不符")
    require(read(root / "selection.json") == slots, "选样清单与归档不符")
    games = []
    for row, pair in zip(slots, proof["pairs"], strict=True):
        clip, group = row["clip"], row["group"]
        job = root / group / clip
        require(
            clip == pair["clip"] and digest(job / "plan.json") == row["plan"],
            "牌局不符",
        )
        for version in ("v18", "v182"):
            receipt = checked(
                job / "video.mp4", root / "sealed" / version / clip, version
            )
            require(
                receipt["input"] == pair["input"]
                and receipt["output"] == pair[version],
                "预测不符",
            )
        book = root / "sealed/books" / (clip + ".json.gz")
        require(digest(book) == pair["books"], "牌谱不符")
        with (
            gzip.open(root / "sealed/v18" / clip / "tracks.jsonl.gz") as src,
            gzip.open(root / "sealed/v182" / clip / "tracks.jsonl.gz") as direct,
        ):
            observations = predict(src, direct)
        if batch == "new":
            with gzip.open(book) as stream:
                require(
                    observations == json.load(stream), "逐帧重放与修订版封存结果不符"
                )
        game = score(job, group, observations)
        require(game["wall"] == row["wall"], "牌墙不符")
        game["slot"] = row["slot"]
        games.append(game)
    with TemporaryDirectory() as tmp:
        out = Path(tmp) / batch
        report(out, games)
        for name in ("results.json", "games.json", "plays.csv"):
            require(
                digest(out / name) == digest(target / name),
                f"{batch}/{name} 复算不一致",
            )
    print(batch, len(games), "盘复算一致")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path, nargs="?", default=ROOT / "build/v182")
    args = cli.parse_args()
    check(args.folder / "validation", "first")
    check(args.folder / "revision", "new")
