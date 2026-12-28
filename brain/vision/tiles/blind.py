"""Run the released observer on a neutral MP4 copy before opening any answer file."""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from functools import cache
from pathlib import Path

HOME = Path(__file__).resolve().parent
RUNTIME = (
    "features.py",
    "predict.py",
    "regions.py",
    "moving.py",
    "observe.py",
    "tracking.py",
    "track.py",
    "weights/faces.onnx",
    "weights/finder.onnx",
    "weights/regions.npz",
    "weights/motion.onnx",
)


PROFILES = {
    "v06": ("track.py", RUNTIME),
    "v07": (
        "v07.py",
        RUNTIME
        + (
            "dual_reader.py",
            "flow.py",
            "v07.py",
            "weights/v07/finder.onnx",
            "weights/v07/regions.npz",
        ),
    ),
}


PROFILES["v08"] = (
    "v08.py",
    PROFILES["v07"][1] + ("action_memory.py", "landings.py", "handoff.py", "v08.py"),
)


PROFILES["v09"] = (
    "v09.py",
    PROFILES["v08"][1] + ("melds.py", "opening.py", "meld_focus.py", "v09.py"),
)


PROFILES["v10"] = (
    "v10.py",
    PROFILES["v09"][1] + ("v10.py", "continuity.py", "river.py", "river_links.py"),
)


PROFILES["v11"] = (
    "v11.py",
    PROFILES["v10"][1] + ("settling.py", "exposure.py", "v11.py"),
)


PROFILES["v12"] = (
    "v12.py",
    PROFILES["v11"][1]
    + (
        "live_review.py",
        "claim_landings.py",
        "packs.py",
        "distant.py",
        "meld_strip.py",
        "weights/distant.onnx",
        "v12.py",
    ),
)


PROFILES["v13"] = (
    "v13.py",
    PROFILES["v12"][1] + ("moves.py", "river_review.py", "river_map.py", "v13.py"),
)


PROFILES["v14"] = (
    "v14.py",
    PROFILES["v13"][1]
    + ("landing_review.py", "river_stay.py", "clear_spot.py", "v14.py"),
)


PROFILES["v15"] = (
    "v15.py",
    PROFILES["v14"][1] + ("reconcile.py", "reconcile_review.py", "taken.py", "v15.py"),
)


PROFILES["v15b"] = (
    "v15b.py",
    PROFILES["v15"][1]
    + ("transfer_window.py", "returning.py", "rechecked.py", "v15b.py"),
)


PROFILES["v15c"] = (
    "v15c.py",
    PROFILES["v15b"][1] + ("position_check.py", "position_review.py", "v15c.py"),
)


PROFILES["v16"] = (
    "v16.py",
    PROFILES["v15c"][1]
    + (
        "recovery.py",
        "recovery_hand.py",
        "recovery_packs.py",
        "recovery_river.py",
        "v16.py",
    ),
)


PROFILES["v17"] = (
    "v17.py",
    PROFILES["v16"][1]
    + ("verified_sets.py", "verified_river.py", "verification.py", "v17.py"),
)


PROFILES["v18"] = (
    "v18.py",
    PROFILES["v17"][1] + ("turn_memory.py", "v18.py"),
)

PROFILES["v182"] = ("v182.py", PROFILES["v18"][1] + ("v182.py",))


@cache
def profiles_from(earliest):
    """The profile registry follows release order. Each observer extends its predecessor."""
    versions = tuple(PROFILES)
    return versions[versions.index(earliest) :]


def digest(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def fingerprint(base=HOME, profile="v06"):
    if profile not in PROFILES:
        raise ValueError("未知观察版本")
    return {name: digest(base / name) for name in PROFILES[profile][1]}


def predict(video, out, profile="v06"):
    entry, runtime = PROFILES[profile]
    if not video.is_file():
        raise FileNotFoundError(video)
    out.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name in runtime:
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(HOME / name, root / name)
        shutil.copyfile(video, root / "clip.mp4")
        receipt = {
            "input": digest(root / "clip.mp4"),
            "observer": fingerprint(root, profile),
        }
        if profile != "v06":
            receipt["profile"] = profile
        subprocess.run(
            [sys.executable, "-E", "-B", entry, "clip.mp4", "-o", "tracks.jsonl"],
            cwd=root,
            check=True,
        )
        pred = out / "tracks.jsonl"
        shutil.copyfile(root / "tracks.jsonl", pred)
        receipt["output"] = digest(pred)
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print("已保存预测", out, flush=True)


def verify(video, out):
    receipt = json.loads((out / "receipt.json").read_text())
    if receipt["input"] != digest(video) or receipt["output"] != digest(
        out / "tracks.jsonl"
    ):
        raise ValueError("录像与预测校验值不符")
    if receipt["observer"] != fingerprint(profile=receipt.get("profile", "v06")):
        raise ValueError("观察程序或权重版本不符")
    return receipt


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--profile", choices=PROFILES, default="v06")
    predict(**vars(p.parse_args()))
