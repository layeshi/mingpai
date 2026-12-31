"""Play the five public development recordings, never any holdout video."""
import argparse
import gzip
import json
import os
from pathlib import Path
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

import cv2

from brain.vision.companion_viewer import source, server
from brain.vision.companion_viewer.presenter import Presenter
from . import trial
from .studio import HOME, check, read, sha
from .viewer import BACKENDS, development_clips

APP = "mingju-companion-v1.3"
ORDER = ("concealed", "claimed", "upgrade", "repeat", "natural")


def build_archive(key, video, data, path, stamp):
    """Match decoded pictures to the actual forward pass, with no second inference."""
    check(key in ORDER and data["video_sha256"] == sha(video), "unexpected demo input")
    presenter = Presenter()
    check([presenter.step(row) for row in data["rows"]] == data["presented"], "presenter drift")
    record = dict(version=1, clip=key, fps=source.FPS, candidate=stamp,
                  video=data["video_sha256"], rows=data["rows"])
    cap = cv2.VideoCapture(str(video))
    try:
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            stage = Path(tmp)/"archive.zip"
            with ZipFile(stage, "w") as z:
                for i, row in enumerate(data["rows"]):
                    ok, image = cap.read()
                    check(ok and row["i"] == i, "short or misaligned clip")
                    ok, jpg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 88])
                    check(ok, "JPEG encoding failed")
                    z.writestr(f"{i}.jpg", jpg.tobytes())
                check(not cap.read()[0], "unexpected extra frame")
                z.writestr("track.json", json.dumps(record, allow_nan=False), compress_type=ZIP_DEFLATED)
            with ZipFile(stage) as z:
                check(z.testzip() is None, "invalid replay archive")
            os.replace(stage, path)
    finally:
        cap.release()


def configure(prepare=False):
    backend = "coreml-kongs"
    folder = HOME/"runs/candidate"
    stamp, frozen = trial.candidate_proof(backend)
    check(trial.dependencies(backend) == frozen, "live runtime differs from replay")
    clips = development_clips()
    check(set(clips) == set(ORDER), "missing development recordings")
    source.CLIPS = {name:clips[name] for name in ORDER}
    source.STORE = HOME/"viewer"/stamp
    if prepare:
        source.STORE.mkdir(exist_ok=True, parents=True)
    for i, row in enumerate(trial.roster(False)):
        key = row["name"]
        output = source.archive(key)
        job, receipt = trial.receipt(row)
        if prepare and not output.exists():
            with gzip.open(folder/f"prediction-{i:02}.json.gz") as stream:
                build_archive(key, job/"video.mp4", json.load(stream), output, stamp)
            print(key, row["frames"], flush=True)
        check(output.is_file(), "prepare the v1.3 replays first")
        with ZipFile(output) as z:
            info = json.loads(z.read("track.json"))
            check(info["candidate"] == stamp and info["clip"] == key and
                  info["video"] == receipt["outputs"]["video.mp4"] and len(info["rows"]) == row["frames"]
                  and len(z.namelist()) == row["frames"] + 1, "wrong demo version")
    return backend


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--prepare", action="store_true")
    cli.add_argument("--port", type=int, default=8836)
    args = cli.parse_args()
    cv2.setNumThreads(2)
    backend = configure(args.prepare)
    if args.prepare:
        return
    import onnxruntime as rt
    check("CoreMLExecutionProvider" in rt.get_available_providers(), "Core ML unavailable")
    with server.Server(args.port, app=APP, backend=backend, **BACKENDS[backend]) as http:
        print(f"http://127.0.0.1:{http.server_port}/", flush=True)
        http.serve_forever()


if __name__ == "__main__":
    main()
