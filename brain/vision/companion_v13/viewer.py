"""Opt-in loopback viewer. Only include completed development recordings."""
import argparse
import json

import cv2

from brain.vision.companion_viewer import server, source
from .benchmark import BACKENDS

TITLES = {"natural": "长局", "repeat": "连续碰牌与转头", "claimed": "接牌成杠",
          "concealed": "手内四张", "upgrade": "碰后加杠"}


def development_clips():
    root = source.HOME / "v13"
    clips = {}
    for name, title in TITLES.items():
        path = root/"selection"/(name+".json")
        if not path.is_file():
            continue
        row = json.loads(path.read_bytes())
        group = "dev" if name == "natural" else "special"
        if row["name"] != name or row["group"] != group:
            raise ValueError("unexpected clip selection")
        job = root/group/row["clip"]
        if job.resolve().parent != root/group:
            raise ValueError("invalid clip location")
        ticket = job/"render-receipt.json"
        if not ticket.exists():
            continue
        receipt = json.loads(ticket.read_bytes())
        video = job/"video.mp4"
        if (video.is_symlink() or receipt["clip"] != row["clip"] or receipt["selection"] != source.digest(path)
                or source.digest(video) != receipt["outputs"]["video.mp4"]):
            raise ValueError("unverified recording")
        clips[name] = (title, str(job.relative_to(source.BUILD)))
    return clips


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--backend", choices=BACKENDS, default="coreml")
    cli.add_argument("--port", type=int, default=8836)
    args = cli.parse_args()
    if args.backend != "opencv":
        import onnxruntime as rt
        if args.backend.startswith("coreml") and "CoreMLExecutionProvider" not in rt.get_available_providers():
            cli.error("Core ML unavailable")
    cv2.setNumThreads(2)
    source.CLIPS.update(development_clips())
    with server.Server(args.port, app="mingju-companion-v1.3-dev", backend=args.backend,
                       **BACKENDS[args.backend]) as http:
        print(f"http://127.0.0.1:{http.server_port}/", flush=True)
        http.serve_forever()


if __name__ == "__main__":
    main()
