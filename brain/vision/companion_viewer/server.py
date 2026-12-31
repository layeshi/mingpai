"""Loopback-only viewer. A paused browser never asks for a new inference."""

import argparse
import base64
import json
import logging
import re
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit
from zipfile import ZipFile

import cv2

from . import source
from .presenter import Presenter

WEB = Path(__file__).with_name("web")
ASSETS = {
    "/": (WEB / "index.html", "text/html"),
    "/app.js": (WEB / "app.js", "text/javascript"),
    "/style.css": (WEB / "style.css", "text/css"),
    "/faces.js": (source.ROOT / "brain/arena/web/faces.js", "text/javascript"),
    "/mark.svg": (WEB / "mark.svg", "image/svg+xml"),
}
APP = "mingju-companion-v1.2"


class Conflict(Exception):
    pass


class Live:
    """One local inference slot. Invalidate stale requests on switch or restart."""

    def __init__(self, **backends):
        self.lock = threading.Lock()
        self.backends = backends
        self.reader = self.token = None

    def close(self):
        if self.reader is not None:
            self.reader.close()
        self.reader = self.token = None

    def start(self, key):
        with self.lock:
            self.close()
            self.count = source.measure(key)
            self.reader = source.recognize(key, **self.backends)
            self.token = secrets.token_hex(16)
            self.presenter = Presenter()
            self.pos = 0
            return {"session": self.token, "count": self.count}

    def request(self, token, i=None):
        with self.lock:
            if i is None:
                if token == self.token:
                    self.close()
                return {}
            if not self.token or self.token != token:
                raise Conflict("本次识别已结束或已在另一页重新开始。")
            if self.pos != i:
                raise Conflict("画面顺序已改变，请重新开始。")
            try:
                row, jpg = next(self.reader)
                if row["i"] != i:
                    raise ValueError("frame sequence mismatch")
                result = self.presenter.step(row)
                self.pos += 1
                if self.pos == self.count:
                    self.close()
                return {"row": result, "jpg": base64.b64encode(jpg).decode("ascii")}
            except Exception:
                self.close()
                raise


def library():
    missing = [path.name for path in source.inputs() if not path.is_file()]
    return {
        "fps": source.FPS,
        "missing": missing,
        "clips": [
            {
                "key": k,
                "title": v[0],
                "replay": source.archive(k).is_file(),
                "live": not missing and source.video(k).is_file(),
            }
            for k, v in source.CLIPS.items()
        ],
    }


def replay(key):
    with ZipFile(source.archive(key)) as z:
        data = json.loads(z.read("track.json"))
    if data["version"] != 1 or data["clip"] != key or data["fps"] != source.FPS:
        raise ValueError("sample version mismatch")
    presenter = Presenter()
    return [presenter.step(row) for row in data["rows"]]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, payload, mime="application/json; charset=utf-8", status=200):
        if isinstance(payload, dict):
            payload = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' data:; "
            "style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'",
        )
        self.end_headers()
        self.wfile.write(payload)

    def route(self):
        path = urlsplit(self.path).path
        if self.command == "GET":
            if path == "/health":
                return self.send({"app": self.server.app})
            if path in ASSETS:
                file, mime = ASSETS[path]
                return self.send(file.read_bytes(), mime + "; charset=utf-8")
            if path == "/api/library":
                return self.send(dict(library(), app=self.server.app, backend=self.server.backend))
            match = re.fullmatch(r"/api/replay/([a-z]+)(?:/(\d{1,4})\.jpg)?", path)
            if match and match[1] in source.CLIPS:
                key, frame = match.groups()
                if frame is None:
                    return self.send({"rows": replay(key)})
                with ZipFile(source.archive(key)) as z:
                    try:
                        image = z.read(frame + ".jpg")
                    except KeyError:
                        return self.send({"error": "无此帧"}, status=404)
                return self.send(image, "image/jpeg")
        elif self.command == "POST":
            if self.headers.get("X-Mingju") != "viewer":
                return self.send({"error": "请从本机页面启动识别"}, status=403)
            start = re.fullmatch(r"/api/start/([a-z]+)", path)
            if start and start[1] in source.CLIPS:
                return self.send(self.server.live.start(start[1]))
            action = re.fullmatch(r"/api/live/([a-f0-9]{32})/(stop|\d{1,4})", path)
            if action:
                return self.send(
                    self.server.live.request(action[1], None if action[2] == "stop" else int(action[2]))
                )
        self.send({"error": "未找到本机资源"}, status=404)

    def do_GET(self):
        host = self.headers.get("Host")
        allowed = {f"{name}:{self.server.server_port}" for name in ("127.0.0.1", "localhost")}
        if host not in allowed or self.headers.get("Origin", "http://" + host) != "http://" + host:
            self.send({"error": "仅允许本机访问"}, status=403)
            return
        try:
            self.route()
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Conflict as exc:
            self.send({"error": str(exc)}, status=409)
        except FileNotFoundError as exc:
            self.send({"error": "缺少本地文件 " + Path(exc.filename).name}, status=404)
        except Exception:
            logging.getLogger(__name__).exception("viewer request failed")
            self.send({"error": "读取录像或识别失败，请重试或查看本机服务日志。"}, status=500)

    do_POST = do_GET


class Server(ThreadingHTTPServer):
    request_queue_size = 32

    def __init__(self, port, *, app=APP, backend="opencv", **backends):
        super().__init__(("127.0.0.1", port), Handler)
        self.app, self.backend = app, backend
        self.live = Live(**backends)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--port", type=int, default=8826)
    args = cli.parse_args()
    cv2.setNumThreads(2)
    with Server(args.port) as server:
        print(f"http://127.0.0.1:{server.server_port}/", flush=True)
        server.serve_forever()
