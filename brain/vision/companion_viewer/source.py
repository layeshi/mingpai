"""Both live play and seekable examples use this one, forward-only pixel pipeline."""

import argparse
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from zipfile import ZipFile

import cv2

from brain.vision.companion import vision_v24 as v
from brain.vision.companion.engine import CompanionEngine, lesson, vision

ROOT = Path(__file__).resolve().parents[3]
BUILD = ROOT / "build"
HOME = BUILD / "companion"
STORE = HOME / "viewer"
FPS = 5
# Only unlocked developer videos. No game labels, recorded moves or deadlines.
CLIPS = {
    "table": ("吃碰与和牌", "v182/validation/rounds/48a90a8627a544e7"),
    "cover": ("遮挡与补看", "v184/new/repeat/0f2868e3db454b2a"),
    "response": ("多种响应", "v21/new/rounds/4f7f0c452b5d4954"),
    "motion": ("转头与追踪", "v21/new/stress/d8910610ff0e409d"),
}


def video(key):
    return BUILD / CLIPS[key][1] / "video.mp4"


def archive(key):
    return STORE / (key + ".zip")


def inputs():
    yield lesson.BINARY
    yield v.regions.WEIGHTS
    for folder, names in (
        (HOME / "weights", ("faces_v24", "finder_v24")),
        (vision.WEIGHTS, (vision.STRIP, vision.ACTION)),
    ):
        for name in names:
            for suffix in (".onnx", ".meta.json"):
                yield folder / (name + suffix)


def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def measure(key):
    cap = cv2.VideoCapture(str(video(key)))
    try:
        n = round(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or n <= 0 or abs(cap.get(cv2.CAP_PROP_FPS) - FPS) > 0.1:
            raise ValueError("需要可读取的 5 fps 长沙录像")
        return n
    finally:
        cap.release()


def live_pipeline(path, *, engine_factory=CompanionEngine, **backends):
    engine = engine_factory()
    return engine, observations(path, engine, **backends)


def recognize(key, **backends):
    """One next() consumes one more frame. Never use smooth_offline or a score file."""
    _, stream = live_pipeline(video(key), **backends)
    try:
        for result, image in stream:
            ok, jpg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 88])
            if not ok:
                raise RuntimeError("画面转换失败")
            yield result, jpg.tobytes()
    finally:
        stream.close()


def obscured(previous, tiles):
    """Track disappearance alone is ambiguous. Look for a covered face on the same track."""
    direct = {}
    covered = []
    for tile in tiles:
        if tile["zone"] != "hand" or tile.get("seat") != 0 or tile.get("id") is None:
            continue
        key = tile["id"]
        if tile["state"] == "clear" and tile.get("code"):
            direct[key] = tile["code"]
        elif tile["state"] == "occluded" and key in previous:
            covered.append(previous[key])
    return direct, sorted(set(covered) - set(direct.values()))


def observations(path, engine, *, finder_backend=None, faces_backend=None, watch_grip=False):
    """Shared pixel-only input for the viewer and out-of-process regression runs."""
    weights = HOME / "weights"
    faces = v.FacesV24Net(weights / "faces_v24.onnx", load_net=faces_backend)
    finder = v.FinderV24Net(weights / "finder_v24.onnx", faces, fast_single_pass=True,
                            hand_zoom=False, load_net=finder_backend)
    stream = v.raw_video_stream(path, finder, faces, engine=engine)
    previous = {}
    try:
        while True:
            start = time.perf_counter()
            try:
                i, image, obs = next(stream)
            except StopIteration:
                return
            record = engine.step(i, image, obs)
            if watch_grip:
                previous, covered = obscured(previous, obs["tiles"])
            elapsed = round((time.perf_counter() - start) * 1000, 1)
            trace = engine.trace[i]
            actions = engine.vision.actions
            last = engine.table.plays[-1] if engine.table.plays else None
            result = {
                "i": i,
                "generatedAt": time.time_ns() // 1_000_000,
                "ms": elapsed,
                "board": record["view"],
                "best": record["discard"],
                "visible": trace["visible"],
                "detected": trace["detections"],
                "seen": engine.hand.opening_complete,
                "expected": engine.expected,
                "active": bool(engine.active_hand),
                "locked": engine.locked,
                "action": actions[-1] if actions and actions[-1]["frame"] == i else None,
                "call": engine.live_calls[-1]
                if engine.live_calls and engine.live_calls[-1]["frame"] == i
                else None,
                "last": [last.seat, last.code, last.confirmed, last.taken] if last else None,
                "healed": i in engine.hand.heals,
                "corrected": [p.seat for p in engine.packs if p.corrected == i],
            }
            if watch_grip:
                result["covered"] = covered
            if hasattr(engine, "away"):
                result["lost_table"] = engine.away
                result["recovered"] = [list(x[1:]) for x in engine.recovered if x[0] == i]
            if hasattr(engine, "kong_hint"):
                result["kong_option"] = engine.kong_hint
            yield result, image
    finally:
        stream.close()


def prepare(key):
    """Atomically publish a complete demo. Timing is measured at recognition time."""
    n = measure(key)
    STORE.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=STORE, delete=False) as tmp:
        path = Path(tmp.name)
    try:
        records = []
        with ZipFile(path, "w") as out:
            for row, jpg in recognize(key):
                out.writestr(f"{row['i']}.jpg", jpg)
                records.append(row)
            if len(records) != n:
                raise ValueError("录像帧数不匹配")
            info = {
                "version": 1,
                "clip": key,
                "fps": FPS,
                "rows": records,
                "files": {str(p.relative_to(ROOT)): digest(p) for p in (video(key), *inputs())},
            }
            out.writestr("track.json", json.dumps(info, allow_nan=False))
        os.replace(path, archive(key))
        print(CLIPS[key][0], n, "帧", archive(key), flush=True)
    finally:
        path.unlink(missing_ok=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description="准备本机可快进的陪打样例")
    cli.add_argument("--clip", choices=list(CLIPS))
    args = cli.parse_args()
    cv2.setNumThreads(2)
    for key in [args.clip] if args.clip else CLIPS:
        prepare(key)
