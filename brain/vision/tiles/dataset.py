"""V01. Build reproducible training scenes and typed labels from the virtual studio."""

import argparse
import hashlib
import json
import os
import random
import shutil
import socket
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from features import CODES

ROOT = Path(__file__).resolve().parents[3]
SPLITS = ("train", "validation", "test")


def wall_id(wall):
    if Counter(wall) != Counter(list(range(27)) * 4):
        raise ValueError("牌墙不是 108 张地区麻将")
    return hashlib.sha256(bytes(wall)).hexdigest()


def split(key):
    bucket = int(key[:8], 16) % 10
    return "train" if bucket < 7 else "validation" if bucket < 9 else "test"


def scenes(count, frames, seed, test_only=False):
    sys.path.insert(0, str(ROOT / "brain/virtual"))
    from plan import build_legacy as build, wall

    # Deterministic quotas. Only the unmodified shuffled wall determines membership.
    n = seed
    seen = set()
    for j in range(count):
        target = ("train", "train", "train", "train", "validation", "test")[j % 6]
        if test_only:
            target = "test"
        while True:
            n += 1
            k = wall_id(wall(n))
            if k not in seen and split(k) == target:
                break
        seen.add(k)
        index = j // 6 if target != "train" else j // 6 * 4 + j % 6
        if test_only:
            index = j
        rng = random.Random(n)
        cfg = {
            "rule": ("cs", "sc")[index % 2],
            "seat": (index + index // 4) % 4,
            "room": ("club", "home")[(index + index // 3) % 2],
            "style": ("jade", "ocean")[(index // 2 + index // 5) % 2],
            "layout": ("natural", "crowded", "tidy")[(index // 2) % 3],
            "light": ("day", "warm", "glare")[index % 3],
            "seed": n,
            "motion": rng.randrange(2**31),
            "visual": rng.randrange(2**31),
            "camera": rng.randrange(2**31),
        }
        plan = build(cfg)
        if wall_id(plan["record"]["wall"]) != k:
            raise ValueError("裁判牌墙和分组不一致")
        actions = [
            e
            for e in plan["events"]
            if e["action"]
            in (
                "PLAY",
                "DRAW",
                "CHI",
                "PENG",
                "BU",
                "GANG",
                "OPEN",
                "SHOW",
                "HU",
                "SELF",
            )
        ]
        # Spread sampling over the round, include moving hands as well as settled tiles.
        ts = []
        for i in range(frames):
            event = actions[
                min(len(actions) - 1, int((i + rng.random()) * len(actions) / frames))
            ]
            f = rng.uniform(0.24, 0.88) if i % 2 else rng.uniform(0.93, 1.12)
            ts.append(
                min(
                    plan["duration"] - 0.01,
                    event["time"] + f * (event["end"] - event["time"]),
                )
            )
        yield dict(plan, times=ts, size=[1152, 648], group=target, wall_id=k)


def render(plan):
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "plan.json"
        path.write_text(json.dumps(plan))
        pipe = Path(d) / "image.jpg"
        os.mkfifo(pipe)
        env = dict(
            os.environ,
            MINGJU_SHOT=str(path),
            SAMPLES="4",
            SIZE="100",
            MINGJU_STILL_PIPE=str(pipe),
        )
        cmd = [
            "blender",
            "-b",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "-P",
            "brain/vision/tiles/stills.py",
        ]
        with subprocess.Popen(
            cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, text=True
        ) as proc:
            count = 0
            try:
                for line in proc.stdout:
                    if not line.startswith("OBSERVATION "):
                        if "Error" in line:
                            print(line, file=sys.stderr)
                        continue
                    i, t, tiles = json.loads(line.split(" ", 1)[1])
                    data = pipe.read_bytes()
                    if (
                        i != count
                        or t != plan["times"][i]
                        or not data.startswith(b"\xff\xd8")
                        or not data.endswith(b"\xff\xd9")
                    ):
                        raise ValueError("三维画面或时刻不匹配")
                    yield data, tiles
                    count += 1
                if proc.wait() or count != len(plan["times"]):
                    raise RuntimeError("Blender 输出不完整")
            finally:
                if proc.poll() is None:
                    proc.terminate()


def annotate(tiles, wall, size):
    if len(size) != 2 or min(size) <= 0:
        raise ValueError("画面尺寸无效")
    if sorted(t["id"] for t in tiles) != list(range(108)):
        raise ValueError("实体牌不完整")
    out = []
    for t in tiles:
        if t["surface"] not in ("face", "back", "edge"):
            raise ValueError("表面类型无效")
        if (
            t["code"] != CODES[wall[t["id"]]]
            or not 0 <= t["visible"] <= t["in_frame"] <= 80
        ):
            raise ValueError("牌面或可见性错误")
        if not t["visible"] or t["surface"] == "edge":
            continue
        q = np.float32(t["quad_px"])
        if q.shape != (4, 2) or not np.isfinite(q).all() or not cv2.isContourConvex(q):
            raise ValueError("投影错误")
        # Mask private codes on backs and obstructed faces, including frame edges.
        face = t["surface"] == "face"
        area = cv2.contourArea(q)
        clear = t["visible"] >= 64 and t["in_frame"] == 80 and area >= 320
        out.append(
            {
                "quad": t["quad_px"],
                "surface": t["surface"],
                "visible": t["visible"],
                "inside": t["in_frame"],
                "clear": clear,
                "code": t["code"] if face and clear else None,
            }
        )
    return out


def store(root, count, frames, seed, memory, workers=1, test_only=False):
    if count <= 0 or frames <= 0 or not 0 <= seed < 2**30:
        raise ValueError("无效的计划")
    if not 1 <= workers <= 2:
        raise ValueError("渲染并发应为 1 或 2")
    if not memory and shutil.disk_usage(ROOT).free < 16 * 1024**3:
        raise OSError("磁盘余量不足，可用 --memory")
    for folder in ("faces", "ocean"):
        if any(
            not (ROOT / "build/virtual" / folder / (code + ".png")).is_file()
            for code in CODES
        ):
            raise ValueError("先运行 brain/virtual/patterns.py 生成完整牌面")
    plans = list(scenes(count, frames, seed, test_only))
    root.mkdir(parents=True, exist_ok=False, mode=0o700)
    samples = {}
    walls = []
    totals = Counter()

    def task(plan):
        return list(render(plan))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for plan, rendered in zip(plans, pool.map(task, plans)):
            group = plan["group"]
            key = plan["wall_id"]
            metadata = {
                "wall": key,
                "split": group,
                "config": plan["config"],
                "times": plan["times"],
                "size": plan["size"],
            }
            walls.append(metadata)
            for i, (data, tiles) in enumerate(rendered):
                name = f"{key[:16]}-{i:03}"
                row = {
                    "name": name,
                    "wall": key,
                    "split": group,
                    "size": plan["size"],
                    "time": plan["times"][i],
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "objects": annotate(tiles, plan["record"]["wall"], plan["size"]),
                }
                if memory:
                    samples[name] = data
                else:
                    if shutil.disk_usage(root).free < 16 * 1024**3:
                        raise OSError("空间不足，可用 --memory")
                    (root / (name + ".jpg")).write_bytes(data)
                with (root / (group + ".jsonl")).open("a") as fp:
                    print(json.dumps(row, separators=(",", ":")), file=fp)
                totals[group] += 1
            print("ready", group, plan["config"]["seed"], totals, flush=True)
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "seed": seed,
                "count": count,
                "frames": frames,
                "memory": memory,
                "totals": totals,
                "walls": walls,
            },
            indent=2,
        )
    )
    if memory:
        address = root / "pixels.sock"
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
            server.bind(str(address))
            server.listen(8)
            print("ready for training", flush=True)
            try:
                while True:
                    client, _ = server.accept()
                    with client:
                        name = (
                            client.makefile("rb").readline(128).strip().decode("ascii")
                        )
                        if name == "stop":
                            break
                        client.sendall(samples.get(name, b""))
            finally:
                address.unlink(missing_ok=True)


def request(root, name):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(10)
        client.connect(str(root / "pixels.sock"))
        client.sendall(name.encode() + b"\n")
        return client.makefile("rb").read()


def rows(root, group):
    if group not in SPLITS:
        raise ValueError(group)
    labels = root / (group + ".jsonl")
    if (
        not labels.exists()
        and (root / "manifest.json").is_file()
        and not json.loads((root / "manifest.json").read_text())["totals"].get(group, 0)
    ):
        return
    with labels.open() as fp:
        for line in fp:
            r = json.loads(line)
            if len(r["wall"]) != 64 or any(
                v not in "0123456789abcdef" for v in r["wall"]
            ):
                raise ValueError("无效牌墙摘要")
            if split(r["wall"]) != group or r["split"] != group:
                raise ValueError("跨组牌墙")
            if (
                r["name"].count("-") != 1
                or r["name"].split("-")[0] != r["wall"][:16]
                or not r["name"].split("-")[-1].isdigit()
            ):
                raise ValueError("样本文件名无效")
            yield r


def pixels(root, r):
    name = r["name"]
    buf = (
        request(root, name)
        if (root / "pixels.sock").exists()
        else (root / (name + ".jpg")).read_bytes()
    )
    if hashlib.sha256(buf).hexdigest() != r["sha256"]:
        raise ValueError("图像摘要不一致")
    img = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
    if img is None or list(img.shape[:2][::-1]) != r["size"]:
        raise ValueError("尺寸不一致")
    return img


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--count", type=int, default=30)
    p.add_argument("--frames", type=int, default=18)
    p.add_argument("--seed", type=int, default=42100)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--memory", action="store_true")
    p.add_argument(
        "--test-only", action="store_true", help="only new held-out walls, no training"
    )
    p.add_argument("--stop", action="store_true")
    a = p.parse_args()
    if a.stop:
        request(a.root, "stop")
    else:
        store(a.root, a.count, a.frames, a.seed, a.memory, a.workers, a.test_only)
