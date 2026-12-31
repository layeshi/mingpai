"""Loopback-only research workstation. Run with python3 brain/arena/server.py."""

import argparse
import json
import mimetypes
import re
import subprocess
import sqlite3
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

import regional_reports
import research
from engine import ROOT, freeze
from live_table import Tables
from store import Run, read

WEB = Path(__file__).with_name("web")


class ArenaServer(ThreadingHTTPServer):
    # A game loads the table, icons, voices and scripts over separate loopback
    # connections. Leave room for simultaneous spectators opening the page.
    request_queue_size = 64


class Workspace:
    def __init__(self, path, binary, regional_binary=None):
        self.path = path
        self.binary = binary
        path.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.live = None
        self.thread = None
        self.tables = Tables(path, regional_binary or binary.with_name("region_exam"))
        for p in path.glob("*/state.json"):
            if read(p)["state"] in ("running", "checking"):
                Run(p.parent, binary).update("paused")

    def lookup(self, key):
        if not re.fullmatch(r"[0-9a-f]{12}", key) or not (self.path / key / "state.json").exists():
            raise ValueError("未找到实验")
        if self.live and self.live.id == key:
            return self.live
        return Run(self.path / key, self.binary)

    def history(self):
        rows = []
        for p in self.path.glob("*/state.json"):
            plan = read(p.with_name("plan.json"))
            c = plan["cfg"]
            rows.append(
                {
                    "id": p.parent.name,
                    "created": plan["created"],
                    "state": read(p)["state"],
                    "label": f"{c['candidate']} / {c['reference']} · {c['count']} 墙",
                }
            )
        return sorted(rows, key=lambda r: r["created"], reverse=True)

    def work(self, run):
        try:
            run.run()
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            IndexError,
            subprocess.SubprocessError,
        ) as exc:
            run.update("invalid", error=str(exc))

    def post(self, command, body):
        if command == "table":
            return self.tables.request(body)
        if command == "regional-review":
            return regional_reports.import_record(self.tables.binary, body)
        if command == "analyze":
            return research.analyze(self.binary,body["rows"])
        with self.lock:
            if command == "probe":
                return research.probe(self.lookup(body["id"]), body["pair"])
            if command == "branch":
                return self.lookup(body["id"]).branch(body["game"], body["step"], body["action"])
            if command == "pause":
                run = self.lookup(body["id"])
                if run != self.live or run.state["state"] != "running":
                    raise ValueError("实验当前未在对战")
                run.paused = True
                return {"id": run.id}
            if self.thread and self.thread.is_alive():
                raise ValueError("已有实验正在运行，请等待或先暂停")
            if command == "start":
                opts = body["config"]
                freeze(self.binary, **opts)
                parent = body.get("parent")
                if parent:
                    self.lookup(parent)
                run = Run(self.path / uuid4().hex[:12], self.binary, opts, parent)
            elif command == "resume":
                run = self.lookup(body["id"])
                if run.state["state"] != "paused":
                    raise ValueError("只可恢复已暂停的实验")
                run.check_plan()
            else:
                raise ValueError("未知操作")
            run.paused = False
            run.update("running")
            self.live = run
            self.thread = threading.Thread(target=self.work, args=(run,))
            self.thread.start()
            return {"id": run.id}


class Handler(BaseHTTPRequestHandler):
    def send(self, content, mime="application/json", status=200):
        data = (
            content
            if isinstance(content, bytes)
            else json.dumps(content, ensure_ascii=False).encode()
        )
        self.send_response(status)
        self.send_header("Content-Type", mime if mime == "audio/mpeg" else mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", "default-src 'self'; media-src 'self' blob:; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(data)

    def handle_api(self, write):
        try:
            port = self.server.server_port
            host = self.headers.get("Host", "")
            if host not in (f"127.0.0.1:{port}", f"localhost:{port}"):
                raise ValueError("仅限本机访问")
            url = urlsplit(self.path)
            api = url.path.removeprefix("/api/")
            if write:
                length = int(self.headers.get("Content-Length", "0"))
                if (
                    length > (65536 if api == "regional-review" else 4096)
                    or length <= 0
                    or self.headers.get("Content-Type") != "application/json"
                    or self.headers.get("Origin") != "http://" + host
                ):
                    raise ValueError("请求来源或格式不正确")
                return self.send(
                    self.server.workspace.post(api, json.loads(self.rfile.read(length)))
                )
            if url.path in ("/voices/zh.mp3", "/voices/cs.mp3", "/voices/sc.mp3"):
                return self.send((WEB / url.path[1:]).read_bytes(), "audio/mpeg")
            if url.path in ("/", "/research.html", "/table.css", "/table.js", "/faces.js", "/table-audio.js",
                            "/app.js", "/style.css", "/vision.html", "/vision.js",
                            "/regional.html", "/regional.js", "/regional.css"):
                file = WEB / ("index.html" if url.path == "/research.html" else url.path[1:] or "table.html")
                return self.send(file.read_bytes(), mimetypes.guess_type(file)[0])
            if api == "history":
                return self.send(self.server.workspace.history())
            params = parse_qs(url.query)
            if api == "regional":
                return self.send(regional_reports.catalog(
                    self.server.regional_dir, params.get("name", [None])[0]
                ))
            if api == "regional-example":
                rule = params["rule"][0]
                if rule not in ("cs", "sc"):
                    raise ValueError("未知玩法")
                return self.send((ROOT / "fixtures" / "regional" / (rule + ".json")).read_bytes())
            if api == "catalog":
                return self.send(research.catalog())
            if api == "sample":
                return self.send(research.sample(params["category"][0],int(params["index"][0])))
            run = self.server.workspace.lookup(params["id"][0])
            if api == "run":
                data = run.details()
                if data["state"] == "complete":
                    data["clusters"] = research.diagnose(run,data)
                return self.send(data)
            if api == "game":
                return self.send(run.game(int(params["game"][0])))
            if api == "plan":
                return self.send(read(run.path / "plan.json"))
            raise ValueError("地址无效")
        except (BrokenPipeError, ConnectionResetError):
            pass
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            IndexError,
            subprocess.SubprocessError,
            sqlite3.Error,
            RuntimeError,
        ) as exc:
            self.send({"error": str(exc)}, status=400)

    def do_GET(self):
        self.handle_api(False)

    def do_POST(self):
        self.handle_api(True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--binary", type=Path, default=ROOT.parent / "build/brain/mingju_match")
    p.add_argument("--regional-binary", type=Path, help="独立指定地方裁判，保留原有配对实验程序")
    p.add_argument("--store", type=Path, default=ROOT.parent / "build/experiments")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--regional-dir", type=Path, help="本机地方评测报告的父目录")
    args = p.parse_args()
    if not args.binary.is_file() or not args.binary.with_name("mingju_audit").is_file():
        p.error("请先构建 mingju_match 和 mingju_audit")
    if args.regional_binary and not args.regional_binary.is_file():
        p.error("未找到指定的地方裁判")
    server = ArenaServer(("127.0.0.1", args.port), Handler)
    server.regional_dir = args.regional_dir
    server.workspace = Workspace(args.store, args.binary, args.regional_binary)
    print(f"明局算法竞技场 http://127.0.0.1:{server.server_port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        if server.workspace.live:
            server.workspace.live.paused = True
    finally:
        server.server_close()
