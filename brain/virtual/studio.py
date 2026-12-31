"""Loopback-only director. A single renderer queue survives page reloads."""

import sys, os, json, secrets, threading, queue, re, subprocess as sp, shutil, mimetypes
from pathlib import Path
from urllib.parse import urlsplit
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from generate import JOBS, ROOT, FORMATS, create, render, read, write, update, window
from plan import build, new_seed
from trajectory import Performance
from collections import OrderedDict

HERE = Path(__file__).resolve().parent
WEB = HERE / "web"
port = 8778
waiting = queue.Queue()
plans = OrderedDict()
lock = threading.RLock()
pending = set()
last_cast = None


class StudioServer(ThreadingHTTPServer):
    # Browsers fetch all 27 tile faces and the plan on a fresh preview.
    request_queue_size = 64


def worker():
    while True:
        job = waiting.get()
        try:
            render(job)
        except Exception as e:
            print(job, e, flush=True)
        finally:
            with lock:
                pending.discard(job.name)
            waiting.task_done()


def enqueue(job):
    with lock:
        if job.name not in pending:
            pending.add(job.name)
            waiting.put(job)


def remember(plan):
    global last_cast
    plan["config"].setdefault("version", plan["record"]["version"])
    plan["config"].setdefault("policy", "replay")
    key = secrets.token_hex(8)
    with lock:
        plans[key] = plan
        last_cast = set(plan["config"]["cast"])
        if len(plans) > 80:
            plans.popitem(last=False)
    eye = Performance(plan)
    return dict(
        version=plan["version"],
        key=key,
        config=plan["config"],
        id=plan["record"]["id"],
        duration=plan["duration"],
        wall=plan["record"]["wall"],
        tracks=plan["tracks"],
        events=plan["events"],
        view=[
            eye.view(i / 12).round(5).tolist()
            for i in range(int(plan["duration"] * 12) + 2)
        ],
    )


def path_for(key):
    if (
        not re.fullmatch("[a-f0-9]{16}", key)
        or not (JOBS / key / "status.json").is_file()
    ):
        raise ValueError("未找到任务")
    return JOBS / key


def action(route, data):
    if not isinstance(data, dict):
        raise ValueError("需要对象")
    if route == "plan":
        opts = data["config"]
        if not isinstance(opts, dict):
            raise ValueError("配置无效")
        plan = build(opts, data.get("source"))
        if (
            not opts.get("cast")
            and opts.get("visual") is None
            and set(plan["config"]["cast"]) == last_cast
        ):
            cast = plan["config"]["cast"]
            cast[-1] = min(set(range(6)) - set(cast))
        return remember(plan)
    if route == "load":
        return remember(read(path_for(data["id"]) / "plan.json"))
    if route in ("resume", "pause"):
        job = path_for(data["id"])
        with lock:
            info = read(job / "status.json")
            if route == "pause" and info["state"] in ("running", "queued"):
                (job / "pause").touch()
                if info["state"] == "queued":
                    update(job, state="paused")
            elif route == "resume" and info["state"] in ("paused", "failed", "queued"):
                (job / "pause").unlink(missing_ok=True)
                update(job, state="queued", error="")
                enqueue(job)
        return read(job / "status.json")
    if route != "render":
        raise ValueError("未知操作")
    count = data.get("count", 1)
    if type(count) != int or count not in range(1, 21):
        raise ValueError("一次支持 1–20 盘")
    with lock:
        plan = plans.get(data["key"])
        if plan is None:
            raise ValueError("预览已过期，请重新生成")
        if len(pending) + count > 30:
            raise ValueError("请先等待队列完成")
    tasks = []
    for n in range(count):
        start = data["start"]
        if n:
            opts = dict(plan["config"])
            if opts.get("policy") == "replay":
                opts.pop("policy")
            prev = set(opts.pop("cast"))
            for k in ["seed", "motion", "camera", "visual"]:
                opts[k] = new_seed()
            plan = build(opts)
            cast = plan["config"]["cast"]
            if set(cast) == prev:
                cast[-1] = min(set(range(6)) - prev)
            if data["length"]:
                start = min(start, max(0, plan["duration"] - data["length"]))
        tasks.append((plan, window(plan, data["quality"], start, data["length"])))
    jobs = [create(p, w) for p, w in tasks]
    for job in jobs:
        update(job, studio=True)
        enqueue(job)
    return dict(ids=[job.name for job in jobs])


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode(
            "utf-8"
        )
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def file(self, path):
        if not path.is_file():
            return self.send_error(404)
        size = path.stat().st_size
        a, b = 0, size - 1
        interval = self.headers.get("Range")
        if interval:
            m = re.fullmatch(r"bytes=(\d+)-(\d*)", interval)
            if not m:
                return self.send_error(416)
            a = int(m[1])
            b = min(b, int(m[2] or b))
            if a > b:
                return self.send_error(416)
        self.send_response(206 if interval else 200)
        if interval:
            self.send_header("Content-Range", f"bytes {a}-{b}/{size}")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(b - a + 1))
        self.send_header(
            "Content-Type",
            mimetypes.guess_type(path.name)[0] or "application/octet-stream",
        )
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; object-src 'none'; frame-ancestors 'none'; style-src 'self' 'unsafe-inline'",
        )
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        with path.open("rb") as fp:
            fp.seek(a)
            while a <= b:
                block = fp.read(min(b - a + 1, 262144))
                if not block:
                    break
                self.wfile.write(block)
                a += len(block)

    def route(self, post):
        host = self.headers.get("Host")
        if host not in (f"127.0.0.1:{port}", f"localhost:{port}"):
            return self.send_error(403)
        path = urlsplit(self.path).path
        if post:
            length = int(self.headers.get("Content-Length", "0"))
            if (
                self.headers.get("Origin") != "http://" + host
                or self.headers.get("Content-Type") != "application/json"
                or not 0 < length <= 262144
            ):
                return self.send_error(403)
            return self.reply(
                action(path.lstrip("/"), json.loads(self.rfile.read(length)))
            )
        if path == "/jobs":
            items = sorted(
                (read(f) for f in JOBS.glob("*/status.json")),
                key=lambda x: x["created"],
                reverse=True,
            )
            return self.reply(
                dict(
                    jobs=items[:100],
                    free=round(shutil.disk_usage(JOBS).free / 1024**3, 1),
                )
            )
        if path in ("/", "/studio.css", "/studio.js", "/preview.js"):
            return self.file(WEB / (path[1:] or "index.html"))
        if path == "/sample.mp4":
            return self.file(JOBS.parent / "changsha.mp4")
        if re.fullmatch("/(ocean|faces)/[WBT][1-9].png", path):
            return self.file(ROOT / "build/virtual" / path[1:])
        m = re.fullmatch(
            "/runs/([a-f0-9]{16})/(video.mp4|events.json|frames.jsonl|record.json|plan.json)",
            path,
        )
        if m:
            return self.file(path_for(m[1]) / m[2])
        self.send_error(404)

    def handle_request(self, post):
        try:
            self.route(post)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except (
            ValueError,
            KeyError,
            TypeError,
            OSError,
            RuntimeError,
            sp.SubprocessError,
            AssertionError,
            IndexError,
            OverflowError,
        ) as e:
            self.reply(dict(error=str(e) or "数据有误"), 400)

    def do_GET(self):
        self.handle_request(False)

    def do_POST(self):
        self.handle_request(True)


if __name__ == "__main__":
    os.chdir(ROOT)
    server = StudioServer(("127.0.0.1", port), Handler)
    JOBS.mkdir(exist_ok=True, parents=True)
    if not (ROOT / "build/virtual/ocean/T1.png").is_file():
        sp.run([sys.executable, "brain/virtual/patterns.py"], check=True)
    for path in JOBS.glob("*/status.json"):
        row = read(path)
        if row.get("studio") and row["state"] in ("running", "queued"):
            update(path.parent, state="paused", error="工作台曾重启，可以续做")
    threading.Thread(target=worker, daemon=True).start()
    print(f"http://127.0.0.1:{port}/", flush=True)
    server.serve_forever()
