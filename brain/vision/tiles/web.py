"""Loopback-only, in-memory playground. No access to game files or uploaded filenames."""

import argparse
import json
import math
import os
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", str(2560 * 2560))

import cv2
import numpy as np
from blind import profiles_from
from dual_reader import DualReader, layout
from flow import Flow
from lesson import compare
from live_review import LiveObserver
from moving import Moving
from observe import observe
from predict import WEIGHTS, Reader
from regions import Regions
from tracking import Tracker
from v08 import Observer
from v09 import Observer as ClaimObserver
from v10 import Observer as RiverObserver
from v12 import Observer as PackObserver
from v13 import Observer as MoveObserver
from v14 import Observer as RiverStayObserver
from v15 import Observer as ReconcileObserver
from v15b import Observer as RecheckedObserver
from v15c import Observer as PositionObserver
from v16 import Observer as RecoveryObserver
from v17 import Observer as VerificationObserver
from v18 import Observer as ReplayObserver
from v182 import Observer as OrderObserver

WEB = Path(__file__).resolve().parent / "web"
EXPERIMENTS = ("v184", "v19", "v20", "v21")
REPLAY = ("v18", "v182", "v183", *EXPERIMENTS)
TYPES = {
    "desktop_resume.js": "text/javascript",
    "public_actions.js": "text/javascript",
    "review_priority.js": "text/javascript",
    "priority_review.js": "text/javascript",
    "resume.js": "text/javascript",
    "resume_review.js": "text/javascript",
    "continuity_recheck.js": "text/javascript",
    "continuity.js": "text/javascript",
    "continuity_review.js": "text/javascript",
    "index.html": "text/html; charset=utf-8",
    "tiles.css": "text/css",
    "tiles.js": "text/javascript",
    "practice.js": "text/javascript",
    "replay.js": "text/javascript",
    "turn_order.js": "text/javascript",
    "turn_review.js": "text/javascript",
    "teaching.js": "text/javascript",
    "teaching.css": "text/css",
    "example.jpg": "image/jpeg",
    "blue.jpg": "image/jpeg",
}


class Viewer(ThreadingHTTPServer):
    # Never share tracking history between tabs. Discard thumbnails on clear/expiry.
    def service_actions(self):
        if self.lock.acquire(False):
            try:
                now = time.monotonic()
                self.sessions = {
                    k: v for k, v in self.sessions.items() if now - v[0] <= 90
                }
            finally:
                self.lock.release()

    def analyse(self, key, ms, image):
        previous = self.sessions.pop(key, None) if key else None
        if previous is None:
            tracker = self.tracker_type()
            thumb = None
            index = 0
        else:
            _, thumb, tracker, index = previous
        preview, row = observe(
            self.reader, self.regions, thumb, image, ms, index, self.grip
        )
        result = (
            tracker.step(row, image, self.reader)
            if self.profile in REPLAY or self.profile in profiles_from("v09")
            else tracker.step(row)
        )
        if key:
            if previous is None and ms > 0:
                result = dict(result, reset=True)
            if len(self.sessions) >= 8:
                self.sessions.pop(next(iter(self.sessions)))
            self.sessions[key] = (time.monotonic(), preview, tracker, index + 1)
        return result


class Handler(BaseHTTPRequestHandler):
    def allowed(self):
        return self.headers.get("Host") in (
            f"127.0.0.1:{self.server.server_port}",
            f"localhost:{self.server.server_port}",
        )

    def reply(self, value, mime="application/json", status=200):
        data = value if isinstance(value, bytes) else json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Length", str(len(data)))
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; media-src blob:; frame-ancestors 'none'; object-src 'none'",
        )
        self.end_headers()
        try:
            self.wfile.write(data)
        except (ConnectionResetError, BrokenPipeError):
            pass

    def do_GET(self):
        if not self.allowed():
            return self.send_error(403)
        if self.path == "/health":
            return self.reply(
                {"service": "mingju-tiles-v1", "profile": self.server.profile}
            )
        name = "index.html" if self.path == "/" else self.path[1:]
        if name not in TYPES:
            return self.send_error(404)
        content = (WEB / name).read_bytes()
        if name == "index.html" and self.server.profile in REPLAY:
            content = content.replace(
                b"<!-- practice-script -->",
                b'<link rel="stylesheet" href="/teaching.css">'
                b'<script defer src="/practice.js"></script>'
                b'<script defer src="/replay.js"></script>'
                b'<script defer src="/teaching.js"></script>',
            ).replace(b"<!-- teaching -->", (WEB / "teaching.html").read_bytes())
            if self.server.profile in ("v182", "v183", *EXPERIMENTS):
                content = content.replace(
                    b'<script defer src="/teaching.js"></script>',
                    b'<script defer src="/teaching.js"></script>'
                    b'<script defer src="/turn_order.js"></script>'
                    b'<script defer src="/turn_review.js"></script>',
                ).replace(
                    b'<div id="lessonBody"',
                    (WEB / "exits.html").read_bytes() + b'<div id="lessonBody"',
                )
            if self.server.profile in ("v183", *EXPERIMENTS):
                content = content.replace(
                    b'<script defer src="/turn_review.js"></script>',
                    b'<script defer src="/turn_review.js"></script>'
                    b'<script defer src="/continuity.js"></script>'
                    b'<script defer src="/continuity_recheck.js"></script>'
                    b'<script defer src="/continuity_review.js"></script>',
                )
            if self.server.profile in EXPERIMENTS:
                content = content.replace(
                    b'<script defer src="/continuity_review.js"></script>',
                    b'<script defer src="/continuity_review.js"></script>'
                    b'<script defer src="/resume.js"></script>'
                    b'<script defer src="/desktop_resume.js"></script>'
                    b'<script defer src="/resume_review.js"></script>',
                ).replace(
                    b"<body>",
                    b'<body data-profile="' + self.server.profile.encode() + b'">',
                )
            if self.server.profile == "v21":
                content = content.replace(
                    b'<script defer src="/desktop_resume.js"></script>',
                    b'<script defer src="/public_actions.js"></script>'
                    b'<script defer src="/desktop_resume.js"></script>',
                ).replace(
                    b'<script defer src="/resume_review.js"></script>',
                    b'<script defer src="/resume_review.js"></script>'
                    b'<script defer src="/review_priority.js"></script>'
                    b'<script defer src="/priority_review.js"></script>',
                )
        elif name == "index.html" and self.server.profile == "v17":
            content = content.replace(
                b"<!-- practice-script -->",
                b'<script defer src="/practice.js"></script>',
            )
        self.reply(content, TYPES[name])

    def do_POST(self):
        if (
            not self.allowed()
            or self.path not in ("/read", "/forget", "/lesson", "/after")
            or self.headers.get("Origin") != "http://" + self.headers["Host"]
            or self.headers.get("Content-Type")
            != (
                "application/json"
                if self.path in ("/lesson", "/after")
                else "image/jpeg"
            )
        ):
            return self.send_error(403)
        if self.path == "/lesson":
            if self.server.profile not in REPLAY:
                return self.send_error(404)
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 4096:
                    raise ValueError("复盘请求长度无效")
                view = json.loads(self.rfile.read(length))
                return self.reply(compare(view))
            except (ValueError, RecursionError):
                return self.reply(
                    {"error": "请核对规则、手牌、定缺、公开牌和副露组合。"}, status=400
                )
            except RuntimeError as exc:
                return self.reply({"error": str(exc)}, status=503)
        try:
            key = self.headers.get("X-Session", "")
            if key and not re.fullmatch("[a-zA-Z0-9-]{24,64}", key):
                raise ValueError
            if self.path == "/after":
                if (
                    self.server.profile != "v20"
                    or not key
                    or int(self.headers.get("Content-Length", "0"))
                ):
                    return self.send_error(400)
                from joint_observer import changes

                with self.server.lock:
                    entry = self.server.sessions.get(key)
                    snapshots = list(entry[2].snapshots) if entry else []
                if not snapshots:
                    return self.send_error(410)
                return self.reply(changes(snapshots))
            if self.path == "/forget":
                with self.server.lock:
                    self.server.sessions.pop(key, None)
                return self.reply({"cleared": True})
            at = float(self.headers.get("X-Time", "0"))
            if not math.isfinite(at) or at < 0:
                raise ValueError
            n = int(self.headers.get("Content-Length", "0"))
            if not 0 < n <= 6 * 1024 * 1024:
                raise ValueError
            data = self.rfile.read(n)
            if not data.startswith(b"\xff\xd8"):
                raise ValueError
            with self.server.lock:
                image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if (
                    image is None
                    or max(image.shape) > 2560
                    or min(image.shape[:2]) < 32
                ):
                    raise ValueError
                start = time.monotonic()
                result = self.server.analyse(key, at, image)
                ms = round((time.monotonic() - start) * 1000)
            self.reply(dict(result, ms=ms, profile=self.server.profile))
        except (ValueError, cv2.error, OverflowError):
            self.reply(
                {"error": "无法读取这一帧，请换一张图片或调整时间。"}, status=400
            )


def serve(port, finder, faces, profile):
    current = profile in REPLAY or profile in profiles_from("v07")
    cv2.setNumThreads(3 if current else 4)
    with Viewer(("127.0.0.1", port), Handler) as server:
        server.profile = profile
        server.regions = layout() if current else Regions()
        candidates = {}
        if profile in EXPERIMENTS:
            from joint_observer import JointObserver, ReviewObserver

            candidates = {
                "v184": ReviewObserver,
                "v19": ReviewObserver,
                "v20": JointObserver,
            }
            if profile == "v21":
                from public_observer import PublicObserver

                candidates["v21"] = PublicObserver
        server.tracker_type = {
            **candidates,
            "v06": Tracker,
            "v07": Flow,
            "v08": Observer,
            "v09": ClaimObserver,
            "v10": RiverObserver,
            "v11": LiveObserver,
            "v12": PackObserver,
            "v13": MoveObserver,
            "v14": RiverStayObserver,
            "v15": ReconcileObserver,
            "v15b": RecheckedObserver,
            "v15c": PositionObserver,
            "v16": RecoveryObserver,
            "v17": VerificationObserver,
            "v18": ReplayObserver,
            "v182": OrderObserver,
            "v183": OrderObserver,
        }[profile]
        server.grip = Moving()
        server.sessions = {}
        server.lock = threading.Lock()
        if profile in ("v19", "v20", "v21"):
            from v19 import VisionReader

            server.reader = VisionReader()
        else:
            server.reader = DualReader() if current else Reader(finder, faces)
        print(f"http://127.0.0.1:{server.server_port}/", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=8779)
    p.add_argument(
        "--profile",
        choices=(*profiles_from("v06"), *EXPERIMENTS),
    )
    p.add_argument("--finder", type=Path)
    p.add_argument("--faces", type=Path)
    args = p.parse_args()
    custom = args.finder or args.faces
    if custom and args.profile in (*profiles_from("v07"), *EXPERIMENTS):
        p.error("自定义模型参数仅适用于单检测器模式")
    serve(
        args.port,
        args.finder or WEIGHTS / "finder.onnx",
        args.faces or WEIGHTS / "faces.onnx",
        args.profile or ("v06" if custom else "v14"),
    )
