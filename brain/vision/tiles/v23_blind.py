"""V23 preregistered blind trial. Only report may score a complete, sealed batch.

Run with the project Python and -B. The controller owns generation and custody.
The isolated worker has only a single clip.mp4, code and detector weights.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import csv
import fcntl
import gzip
import hashlib
import io
import itertools
import json
import math
import os
from pathlib import Path
import platform
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from types import FunctionType

import cv2
import numpy as np

HOME = Path(__file__).resolve().parent
sys.path.insert(0, str(HOME))
import v23_decode as core
import public_challenges
import public_rounds
import stay_rounds as stay
import assessment
import plan
import studio
import v21

d, trials, audit = core.d, core.trials, core.audit
ROOT, require, digest, read = core.ROOT, core.require, audit.digest, audit.read
EVIDENCE = ROOT / "brain/evidence/vision-v23"
DEV = ROOT / "build/v21/new"
FIXED = "9bde58a2d21449db"
FIXED_SOURCE = (DEV / "repeat" / FIXED / "video.mp4",
                DEV / "sealed" / FIXED / "candidate.tracks.gz", "candidate")
EXCLUDED = "bcb4db0d1e50aed357ab2cad56aa5ce768cd95033e8ce7d8ad5348d862f1db7a"
IMPLEMENTATION = "57badf67418e0074348316ec6ef0e2c0cdabf669c0f1dbe741e71c7f0ee1a5ef"
B10 = "e6ba0d02a92de4c79b15fa69e10e3947127a9d40a6b3ff320c4a7f379441505e"
GROUPS = (("rounds", 4_120_000, tuple(range(8))),
          ("repeat", 4_220_000, tuple(range(8))),
          ("stress", 4_320_000, (0, 2, 5, 1)))
FORMAT = [1024, 576, 5]
VERSIONS = ("v21", "v22", "v23")
ARMS = ("arm_a", "arm_b", "arm_c")
BRANCHES = {"": "cs-v1", "W": "sc-v1", "B": "sc-v1", "T": "sc-v1"}
META = ("plan", "settings", "record", "events")
CONFIG = dict(v21="public_stream.cjs", v22_candidate=["04", "05", "06", "early_table_seat"],
              v23_candidate="v23_core", switches=[], features=list(core.FEATURES),
              branches=BRANCHES, format=FORMAT, policy="B11")


def slots():
    return [(group, base, j) for group, base, indices in GROUPS for j in indices]


def anon_ids():
    return [f"anon-{i:02}" for i in range(1, len(slots()) + 1)]


def sha_json(value):
    return d.sha(d.wire(value))


def publish(path, data):
    """No partial reads or replacing existing evidence, even with racing processes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        name = Path(tmp.name)
        try:
            tmp.write(data)
            tmp.flush()
            os.fchmod(tmp.fileno(), 0o400)
            os.fsync(tmp.fileno())
            os.link(name, path)
        finally:
            name.unlink(missing_ok=True)


def save(path, value):
    data = d.wire(value) + b"\n"
    publish(path, gzip.compress(data, compresslevel=3, mtime=0) if path.suffix == ".gz" else data)


def sealed(path):
    require(path.is_file() and not path.is_symlink() and not path.stat().st_mode & 0o222,
            f"缺失或可改写的封存文件 {path}")
    return read(path)


@contextmanager
def lock(path):
    with path.open("a") as fp:
        fcntl.flock(fp, fcntl.LOCK_EX)
        yield


def exclusions():
    data = read(EVIDENCE / "excluded-walls.json")
    walls = data["walls"]
    require(len(set(walls)) == len(walls) == data["count"] == 326 and
            all(trials.DIGEST.fullmatch(k) for k in walls) and
            d.sha(("\n".join(sorted(walls)) + "\n").encode()) == data["sha256_lf"] == EXCLUDED,
            "排除墙清单不符")
    return set(walls)


def version(*args):
    return subprocess.check_output(args, text=True, timeout=60).splitlines()[0].strip()


def tool_versions():
    versions = dict(python=platform.python_version(), opencv=cv2.__version__, numpy=np.__version__,
                    node=version("node", "--version"), blender=version("blender", "--version"),
                    ffmpeg=version("ffmpeg", "-version"), ffprobe=version("ffprobe", "-version"))
    paths = {k: Path(shutil.which(k)) for k in ("blender", "node", "ffmpeg", "ffprobe")}
    paths["python"] = Path(sys.executable)
    app = Path("/Applications/Blender.app/Contents/MacOS/Blender")
    if app.is_file():
        paths["blender_app"] = app
    return dict(versions=versions, sha256=sha_json(versions),
                binaries={k: digest(p) for k, p in paths.items()})


def runtime_files():
    for pattern in ("*.py", "*.cjs", "web/*.js", "weights/**/*.onnx", "weights/**/*.npz"):
        yield from HOME.glob(pattern)
    yield from (ROOT / "brain/virtual").glob("*.py")
    for name in ("brain/arena/live_table.py", "brain/lab/external/exam.py"):
        yield ROOT / name


def environment():
    """Take the first snapshot BEFORE looking for seeds. Recheck at every handoff."""
    require(__debug__, "必须启用 Python 断言")
    files = set(runtime_files())
    judges = {rule: str(plan.binary(rule).relative_to(ROOT)) for rule in ("cs-v1", "sc-v1")}
    files.update(ROOT / name for name in judges.values())
    files.update([HOME / "lesson.cpp", ROOT / "src/base.py", ROOT / "brain/fixtures/regional/cs.json",
                  ROOT / "build/v18/core/mingju_review", *FIXED_SOURCE[:2]])
    for sub in ("assets", "faces", "ocean"):
        folder = ROOT / "build/virtual" / sub
        require(folder.is_dir(), f"缺少场景资产 {sub}")
        files.update(p for p in folder.rglob("*") if p.is_file() and p.name != ".DS_Store"
                     and "__pycache__" not in p.parts)
    for name in ("assets/system/packs/makehuman_system_assets.json", "faces/T1.png", "ocean/T1.png"):
        files.add(ROOT / "build/virtual" / name)
    for name in ("vision-tiles/manifest", "vision-tiles/confirm-manifest", "tracking/clips-development",
                 "tracking/clips-test", "tracking/clips-verified", "vision-public/holdout/freeze",
                 "vision-event-recovery/summary"):
        files.add(ROOT / "brain/evidence" / (name + ".json"))
    for name in ("action_v23", "strip_v23"):
        files.update(ROOT / "build/v23/weights" / (name + ext) for ext in (".onnx", ".meta.json"))
    prereg = {name: digest(EVIDENCE / name) for name in
              ("blind-prereg.md", "excluded-walls.json", "summary.json", "ablation.json")}
    return dict(runtime={str(p.relative_to(ROOT)): digest(p) for p in sorted(files)},
                evidence=prereg, configuration=CONFIG, tools=tool_versions(), judges=judges)


def admission(env):
    exclusions()
    summary = read(EVIDENCE / "summary.json")
    dev = read(EVIDENCE / "ablation.json")
    previous = read(ROOT / "brain/evidence/vision-event-recovery/summary.json")
    impl = dev["implementation"]
    require(sha_json(sorted(impl.items())) == summary["implementation_sha256"] == IMPLEMENTATION
            and impl["build/v18/core/mingju_review"] == B10, "开发实现摘要不符")
    require(summary["selected"] == dev["selected"] == "v23_core" and
            summary["switches"] == dev["arms"]["v23_core"] == [] and
            summary["v23_candidate"] == dev["results"]["v23_core"] and
            previous["switches"] == ["early_table_seat"] and
            dev["fixed_unstable"] == previous["fixed_unstable"] and
            dev["fixed_unstable"]["clip"] == FIXED, "候选或回归样本漂移")
    original = read(ROOT / "brain/evidence/vision-public/holdout/freeze.json")
    for name, expected in {**original["runtime"], **impl}.items():
        # The current generator and referee are locked at registration. The
        # inference and comparison programs must also match development.
        if name.startswith(("brain/vision/tiles/", "build/v23/weights/")) or name == "build/v18/core/mingju_review":
            require(env["runtime"].get(name) == expected, f"开发版本变化 {name}")
    obs = next(g for g in dev["rounds"] if g["clip"] == FIXED)["games"]["v21"]["observations"]
    for p, key in zip(FIXED_SOURCE, ("input_sha256", "tracks_sha256")):
        require(digest(p) == obs[key], "固定回归输入不符")


def choose(group, base, slot, used, *, existing=None):
    """Use stay.choose unchanged, with a local finite count and a final short batch.

    Its original outer loop is infinite. Bind only this invocation's globals,
    never change the imported module or let islice discard the last batch.
    """
    low = base + slot * 10000

    def seeds(start):
        require(start == low, "起点不符")
        if existing is not None:
            return (existing["config"]["seed"],)
        return range(start, start + 10000)

    def take(source, n):
        batch = list(itertools.islice(source, n))
        require(batch, f"区间耗尽，缺槽 {group}/{slot}")
        return batch

    def build(cfg):
        if existing is None:
            return plan.build_legacy(cfg)
        require(plan.options(dict(cfg, version=cfg["rule"] + "-v1")) == existing["config"],
                "机位、光照、风格或种子不符")
        return {k: v for k, v in existing.items() if k != "glances"}

    fn = stay.choose
    scope = dict(fn.__globals__, count=seeds, islice=take, build=build,
                 split=lambda key: None if key in used else stay.split(key))
    selector = FunctionType(fn.__code__, scope)
    return selector(slot, base, public_rounds.specialty if group == "stress" else None)


def metadata(job):
    return {key: digest(job / (key + ".json")) for key in META}


def check_selection(rows, used):
    require([(r["group"], r["slot"]) for r in rows] == [(g, j) for g, _, j in slots()],
            "缺盘或槽位顺序错误")
    walls = {r["wall"] for r in rows}
    require(not walls & used and len(walls) == len(rows) == len({r["clip"] for r in rows}),
            "历史墙、重复墙或重复原片")
    for r in rows:
        require(re.fullmatch("[a-f0-9]{16}", r["clip"]) and trials.DIGEST.fullmatch(r["wall"])
                and r.get("parent_wall", r["wall"]) == r["wall"], "非法片号或衍生墙")


def job_path(root, row):
    job = root / row["group"] / row["clip"]
    require(job.resolve() == job and job.is_dir(), "工作目录异常")
    return job


def validate(root):
    rows = sealed(root / "selection.json")
    used = exclusions()
    check_selection(rows, used)
    for row, (group, base, j) in zip(rows, slots(), strict=True):
        job = job_path(root, row)
        require(all(row[k] == v for k, v in metadata(job).items()), "计划或设置漂移")
        game, spec, _, wall, full = assessment.check_meta(job)
        seed = game["config"]["seed"]
        low = base + 10000 * j
        require(low <= seed < low + 10000 and wall == row["wall"] == stay.wall_id(stay.wall(seed))
                and stay.split(wall) == "test", "种子、牌墙或分区不符")
        require(full and spec == dict(quality="evaluation", format=FORMAT, frames=round(5 * game["duration"]),
                                      start=0, length=spec["frames"] / 5), "必须使用原生全片")
        require(game["config"]["policy"] == "B11" and game["record"]["players"] == ["B11"] * 4
                and game["record"]["version"] == ("cs-v1", "sc-v1")[j % 2]
                and game["record"]["rule"] == game["config"]["rule"]
                and choose(group, base, j, used, existing=game) == game, "对局条件不符")
        used.add(wall)
    return rows


def prepare(root):
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    reserved = ("registration.json", "selection.json", "freeze.json", "sealed", "inbox",
                "control.json", "routing.json", "predictions.json", *(g for g, _, _ in GROUPS))
    require(not any(os.path.lexists(root / name) for name in reserved), "禁止覆盖既有盲测目录")
    unopened(root)
    env = environment()
    admission(env)
    save(root / "registration.json", env)
    used, rows = exclusions(), []
    gen = stay.generate
    old, formats = gen.JOBS, gen.FORMATS
    try:
        gen.FORMATS = dict(formats, evaluation=FORMAT)
        for group, base, j in slots():
            gen.JOBS = root / group
            game = choose(group, base, j, used)
            wall = stay.wall_id(game["record"]["wall"])
            require(wall not in used, "牌墙碰撞")
            used.add(wall)
            job = gen.create(game, gen.window(game, "evaluation", 0, 0))
            rows.append(dict(group=group, slot=j, clip=job.name, wall=wall, **metadata(job)))
            print("selected", group, j, job.name, flush=True)
    finally:
        gen.JOBS, gen.FORMATS = old, formats
    check_selection(rows, exclusions())
    require(env == environment(), "选样期间依赖变化")
    save(root / "selection.json", rows)


def freeze(root):
    root = root.resolve()
    require(not any((root / k).exists() for k in
                    ("sealed", "freeze.json", "control.json", "inbox", "opened.json", "predictions.json")),
            "禁止重复冻结")
    rows = validate(root)
    env = environment()
    require(sealed(root / "registration.json") == env, "选样前后依赖漂移")
    admission(env)
    rng = secrets.SystemRandom()
    rng.shuffle(rows)
    order = list(ARMS)
    rng.shuffle(order)
    queue, clips = {}, {}
    for anon, row in zip(anon_ids(), rows, strict=True):
        job = job_path(root, row)
        require({p.name for p in job.iterdir()} == {"status.json", *(k + ".json" for k in META)}
                and read(job / "status.json")["state"] == "queued", "冻结前已有渲染或其它输出")
        queue[anon] = read(job / "settings.json")["frames"]
        clips[anon] = row["clip"]
    save(root / "control.json", dict(clips=clips, versions=dict(zip(order, VERSIONS))))
    save(root / "routing.json", order)
    frozen = dict(**env, queue=queue, routing=digest(root / "routing.json"),
                  registration=digest(root / "registration.json"),
                  control=digest(root / "control.json"), selection=digest(root / "selection.json"))
    save(root / "freeze.json", frozen)
    save(root / "freeze.sha256", digest(root / "freeze.json"))


def guard(root, *, anonymous=False):
    """Opaque custody hashes only. No plan, labels or private mapping parsed here."""
    stamp = sealed(root / "freeze.sha256")
    require(digest(root / "freeze.json") == stamp, "freeze.json 被修改")
    frozen = sealed(root / "freeze.json")
    require(list(frozen["queue"]) == anon_ids() and sorted(sealed(root / "routing.json")) == list(ARMS),
            "匿名片序或版本缺失")
    keys = ("registration", "routing") if anonymous else ("registration", "routing", "selection", "control")
    for key in keys:
        require(digest(root / (key + ".json")) == frozen[key], f"{key} 漂移")
    current = environment()
    require(all(frozen[k] == v for k, v in current.items()) and
            sealed(root / "registration.json") == current, "运行文件、工具或登记漂移")
    return frozen, stamp


def controlled(root, frozen):
    private = sealed(root / "control.json")
    rows = {r["clip"]: r for r in validate(root)}
    require(set(private["clips"].values()) == rows.keys() and
            list(private["clips"]) == anon_ids() and
            private["versions"] == dict(zip(sealed(root / "routing.json"), VERSIONS)), "受控映射漂移")
    result = {k: rows[v] for k, v in private["clips"].items()}
    for anon, row in result.items():
        require(frozen["queue"][anon] == read(job_path(root, row) / "settings.json")["frames"],
                "匿名帧数不符")
    return result


def unopened(root):
    for name in ("opened.json", "report.json", "scored-summary.json", "scored-games.json",
                 "games.json.gz", "turns.csv", "scenarios.json", "files.json"):
        require(not (root / name).exists(), "已开分或存在提前评分产物")


def handoff(path, anon, n, stamp, *, labels=False):
    receipt = sealed(path / "render-receipt.json")
    outputs = receipt["outputs"]
    require(receipt == dict(clip=anon, freeze=stamp, format=FORMAT, frames=n, step_ms=200,
                            tiles=n * 108, outputs=outputs) and
            set(outputs) == {"video.mp4", "frames.jsonl"}, "渲染收据来源或帧数不符")
    for name, expected in outputs.items():
        require(trials.DIGEST.fullmatch(expected), "渲染摘要格式错误")
        if labels or name == "video.mp4":
            require(not (path / name).is_symlink() and digest(path / name) == expected,
                    f"渲染结果变化 {anon}/{name}")
    return receipt


def commit_render(job, anon, n, stamp):
    """Called only on the generator side, including for a resumed completed job."""
    require(read(job / "status.json")["state"] == "done", "渲染尚未完成")
    outputs = {k: digest(job / k) for k in ("video.mp4", "frames.jsonl")}
    # Native validator checks ffprobe PTS, decoded shape, trajectory, tile IDs,
    # wall faces, codes, visibility, counts and label clocks against the plan.
    checked = assessment.validate(job)
    require(checked["frames"] == n and checked["tiles"] == n * 108 and not checked["wall_faces"]
            and all(digest(job / k) == v for k, v in outputs.items()), "成片校验失败")
    save(job / "render-receipt.json", dict(clip=anon, freeze=stamp, format=FORMAT,
                                          frames=n, step_ms=200, tiles=108*n, outputs=outputs))


def deliver(root, job, anon, n, stamp):
    original = handoff(job, anon, n, stamp, labels=True)
    inbox = root / "inbox"
    inbox.mkdir(exist_ok=True)
    target = inbox / anon
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            staged = Path(tmp) / "ready"
            staged.mkdir()
            shutil.copyfile(job / "video.mp4", staged / "video.mp4")
            save(staged / "render-receipt.json", original)
            require(handoff(staged, anon, n, stamp) == original, "原片复制失败")
            staged.rename(target)
    require(handoff(target, anon, n, stamp) == original, "匿名交接不一致")


def render_one(args):
    root, anon, row, n, stamp = args
    job = job_path(root, row)
    with lock(job / "custody.lock"):
        unopened(root)
        require(guard(root)[1] == stamp and all(row[k] == v for k, v in metadata(job).items()),
                "渲染输入变化")
        if not (job / "render-receipt.json").exists():
            require(not (root / "inbox" / anon).exists() and not (root / "sealed" / anon).exists(),
                    "已交接原片丢失收据")
            # studio.render is generate.render. Each process has its own JOBS
            # and the native render.lock therefore lives in this job only.
            gen = stay.generate
            old = gen.JOBS
            try:
                gen.JOBS = job
                if read(job / "status.json")["state"] == "paused":
                    (job / "pause").unlink(missing_ok=True)
                studio.render(job)
                require(guard(root)[1] == stamp and all(row[k] == v for k, v in metadata(job).items()),
                        "渲染期间发生漂移")
                commit_render(job, anon, n, stamp)
            except (Exception, KeyboardInterrupt) as exc:
                status = read(job / "status.json")
                save(job / "failures" / f"{time.time_ns()}.json",
                     dict(status=status, freeze=stamp, error=repr(exc)))
                if status["state"] == "done":
                    gen.update(job, state="failed", error=str(exc))
                raise
            finally:
                gen.JOBS = old
        deliver(root, job, anon, n, stamp)
        print("ready", anon, flush=True)


def render(root, workers=1, clips=None):
    root = root.resolve()
    unopened(root)
    frozen, stamp = guard(root)
    rows = controlled(root, frozen)
    wanted = set(clips or rows)
    require(workers > 0 and wanted <= (rows.keys() | {r["clip"] for r in rows.values()}),
            "非法并行数或未知片号")
    jobs = [(root, a, r, frozen["queue"][a], stamp) for a, r in rows.items()
            if a in wanted or r["clip"] in wanted]
    if workers == 1:
        for job in jobs:
            render_one(job)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            list(pool.map(render_one, jobs))


# Inference boundary. There is no rule selection, arm map, clip identifier or
# file belonging to the generator in the worker's input.
def decode(pairs):
    """V23.4 core.predict with explicit patches and no coalescing of equal arms."""
    lines, hashes, facts, continuity = core.observe(pairs)
    baseline = d.ledger(lines)
    states = baseline.pop("states")
    decoder = d.decode(facts, states)
    middle = d.combine(d.inputs(facts, decoder, True), d.enhancements(facts, states, decoder),
                       ("early_table_seat",))
    extra = core.features(facts, states, decoder)
    last = d.combine(middle, extra, core.FEATURES)
    native = json.loads(subprocess.check_output(
        ["node", HOME / "public_stream.cjs"], input=b"\n".join(lines)))["source"]
    # public_stream emits final snapshots. Use the zero-revision trace for
    # first publication and gate telemetry, retaining the native book itself.
    require(all(all(rec[k] == trace[k] for k in rec)
                for rec, trace in zip(native["records"], baseline["records"], strict=True)),
            "无修订逐帧回放与原生输出不一致")
    books = (native, d.ledger(lines, middle), core.ledger(lines, last))
    result = []
    for patch, book in zip(({}, middle, last), books, strict=True):
        stream = d.seal(hashes, patch, book)
        result.append(dict(book=book, patches=patch, stream=stream,
                           evidence=trials.check_evidence(patch, facts),
                           receipt=sha_json([stream, book["plays"]])))
    result[0]["trace"] = baseline
    result[2].update(continuity=continuity, late=extra["late"])
    return result


def worker():
    cv2.setNumThreads(2)
    video, tracks = Path("clip.mp4"), Path("base.tracks.gz")
    with io.StringIO() as stream:
        v21.run(video, stream)
        publish(tracks, gzip.compress(stream.getvalue().encode(), compresslevel=3, mtime=0))
    for i, payload in enumerate(decode(d.pictures((video, tracks, "candidate")))):
        save(Path(f"{i}.json.gz"), payload)


def run_isolated(video, output, frozen, routing):
    with tempfile.TemporaryDirectory() as name:
        sandbox = Path(name)
        for p in runtime_files():
            rel = p.relative_to(ROOT)
            target = sandbox / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, target)
            require(digest(target) == frozen["runtime"][str(rel)], "运行副本不一致")
        shutil.copyfile(video, sandbox / "clip.mp4")
        before = digest(sandbox / "clip.mp4")
        env = {"PATH": os.environ["PATH"], "HOME": name, "TMPDIR": name}
        subprocess.run([sys.executable, "-I", "-B", "-c",
                        "import sys; sys.path.insert(0,'brain/vision/tiles'); "
                        "from v23_blind import worker; worker()"],
                       cwd=sandbox, env=env, check=True)
        require(before == digest(video) == digest(sandbox / "clip.mp4"), "预测期间换片")
        # Only the custodian names the returned streams. The worker never
        # receives the routing order or even the anonymous ID.
        publish(output / "base.tracks.gz", (sandbox / "base.tracks.gz").read_bytes())
        for i, arm in enumerate(routing):
            publish(output / (arm + ".json.gz"), (sandbox / f"{i}.json.gz").read_bytes())


def source(root, anon):
    return (root / "inbox" / anon / "video.mp4", root / "sealed" / anon / "base.tracks.gz",
            "candidate")


def inspect_payload(payload, inputs, segments):
    book = payload["book"]
    trace = payload.get("trace", book)
    patches = {int(k): v for k, v in payload["patches"].items()}
    require(payload["stream"] == d.seal(inputs, patches, book) and
            payload["receipt"] == sha_json([payload["stream"], book["plays"]]),
            "逐帧摘要或发布摘要漂移")
    require(all(0 <= k < len(inputs) for k in patches) and
            trials.check_evidence(patches, segments) == payload["evidence"], "修订证据不符")
    issued = []
    for i, (r, t) in enumerate(zip(book["records"], trace["records"], strict=True)):
        require(r["frame"] == t["frame"] == i and r["segment"] == t["segment"] == segments[i]["segment"]
                and t["gates"].keys() == BRANCHES.keys() and "receipts" in t
                and all(r[k] == t[k] for k in ("cs", "sc"))
                and all(all(type(g.get(k)) is bool for k in
                            ("comparison_allowed", "current_action_stable", "history_resolved"))
                        for g in t["gates"].values()),
                "帧、段或门控不完整")
        for play in t["issued"]:
            require(play["frame"] <= i and play["segment"] == t["segment"], "首报跨段或超前")
            issued.append(play)
    require(issued == trace["plays"], "首报日志不完整")
    for p in book["plays"] + issued:
        f = p["frame"]
        require(0 <= f < len(inputs) and p["segment"] == segments[f]["segment"] and
                p["candidates"].keys() == BRANCHES.keys(), "分支缺失或跨段首报")
        for lack, c in p["candidates"].items():
            at = c.get("frame")
            if at is not None:
                require(0 <= at <= f and segments[at]["segment"] == p["segment"] and
                        not any(t["reset"] for t in segments[at + 1:f + 1]), "跨段或未来取证")
            view = c.get("view")
            if view:
                require(at is not None and view["missing"] == lack and view["rule"] == BRANCHES[lack]
                        and core.rules.validate(**view).status == "pass", "非法比较输入")


def forecast(folder, inbox, receipt, *, create=False, deep=False):
    """Bind three independent receipts to the very same MP4 and compressed observations."""
    tracks = folder / "base.tracks.gz"
    require(tracks.is_file() and not tracks.is_symlink() and not tracks.stat().st_mode & 0o222,
            "缺失或可改写的观测")
    shared = dict(clip=receipt["clip"], freeze=receipt["freeze"], frames=receipt["frames"],
                  render=digest(inbox / "render-receipt.json"), input=receipt["outputs"]["video.mp4"],
                  observations=digest(tracks))
    if deep:
        inputs, segments = [], []
        for row, image in d.pictures((inbox / "video.mp4", tracks, "candidate")):
            require(row["size"] == FORMAT[:2] and not any(row.get(k) for k in
                    ("manual", "edits", "revisions", "hand_candidate", "visual_confirmation")),
                    "非法底层观测")
            h = hashlib.sha256(image)
            h.update(d.wire(row))
            inputs.append(h.hexdigest())
            segments.append(dict(segment=row["segment"], reset=row["reset"]))
        require(len(inputs) == receipt["frames"], "观测长度不符")
    predictions = {}
    for arm in ARMS:
        path = folder / (arm + ".json.gz")
        proof = folder / (arm + ".receipt.json")
        require(path.is_file() and not path.is_symlink() and not path.stat().st_mode & 0o222,
                "缺失或可改写的预测")
        values = dict(**shared, arm=arm, output=digest(path), branches=BRANCHES)
        if deep:
            payload = read(path)
            inspect_payload(payload, inputs, segments)
            values.update(stream=sha_json(payload["stream"]), receipt=payload["receipt"])
        if create:
            require(deep, "未验证逐帧输出")
            save(proof, values)
        record = sealed(proof)
        require(all(record.get(k) == v for k, v in values.items()), "版本收据不符")
        predictions[arm] = dict(record, sha256=digest(proof))
    total = dict(**shared, predictions=predictions)
    if create:
        save(folder / "receipt.json", total)
    require(total == sealed(folder / "receipt.json"), "封存收据不符")
    return total


def predict(root, watch=False, poll=15):
    root = root.resolve()
    require(math.isfinite(poll) and poll > 0, "轮询时间无效")
    unopened(root)
    frozen, stamp = guard(root, anonymous=True)
    routing = sealed(root / "routing.json")
    dest = root / "sealed"
    dest.mkdir(exist_ok=True)
    with lock(root / "predict.lock"):
        pending = dict(frozen["queue"])
        done = {}
        while pending:
            for anon, n in list(pending.items()):
                inbox, folder = root / "inbox" / anon, dest / anon
                if not (inbox / "render-receipt.json").is_file():
                    require(watch and not folder.exists(), f"缺少渲染收据 {anon}")
                    continue
                unopened(root)
                require(not inbox.is_symlink() and {p.name for p in inbox.iterdir()} ==
                        {"video.mp4", "render-receipt.json"}, "匿名目录夹带文件")
                rr = handoff(inbox, anon, n, stamp)
                require(guard(root, anonymous=True)[1] == stamp, "预测前冻结变化")
                if not folder.exists():
                    require(not (root / "predictions.json").exists(), "禁止重建已封存预测")
                    with tempfile.TemporaryDirectory(dir=root) as tmp:
                        out = Path(tmp) / "out"
                        out.mkdir()
                        run_isolated(inbox / "video.mp4", out, frozen, routing)
                        require(guard(root, anonymous=True)[1] == stamp and handoff(inbox, anon, n, stamp) == rr,
                                "预测期间输入变化")
                        forecast(out, inbox, rr, create=True, deep=True)
                        out.rename(folder)
                    print("sealed", anon, flush=True)
                done[anon] = forecast(folder, inbox, rr)
                del pending[anon]
            if pending:
                time.sleep(poll)
                require(digest(root / "freeze.json") == stamp, "轮询期间冻结变化")
        items = [done[a] for a in frozen["queue"]]
        require(len({r["input"] for r in items}) == len({r["observations"] for r in items}) == len(items),
                "重复原片或观测")
        path = root / "predictions.json"
        if not path.exists():
            save(path, items)
        require(sealed(path) == items, "预测批次被替换")


def check_batch(root, *, deep):
    frozen, stamp = guard(root)
    queue = frozen["queue"]
    require((root / "predictions.json").is_file(), "尚未封存全部预测")
    items = sealed(root / "predictions.json")
    require([r["clip"] for r in items] == list(queue) and
            len({r["input"] for r in items}) == len({r["observations"] for r in items}) == len(queue)
            and all(r["predictions"].keys() == set(ARMS) for r in items), "缺盘、重复观测或缺版本")
    for name in ("sealed", "inbox"):
        folder = root / name
        require(folder.is_dir() and not folder.is_symlink() and
                {p.name for p in folder.iterdir() if p.is_dir()} == queue.keys(), "匿名批次不完整")
    # Check every anonymous receipt before accessing the generator side.
    renders = []
    for item in items:
        anon = item["clip"]
        inbox, output = root / "inbox" / anon, root / "sealed" / anon
        require(not inbox.is_symlink() and not output.is_symlink() and
                {p.name for p in inbox.iterdir()} == {"render-receipt.json", "video.mp4"},
                "匿名输入夹带文件")
        rr = handoff(inbox, anon, queue[anon], stamp)
        require(forecast(output, inbox, rr) == item, "预测批次与收据不符")
        renders.append(rr)
    rows = controlled(root, frozen)
    for rr, item in zip(renders, items, strict=True):
        anon = item["clip"]
        job = job_path(root, rows[anon])
        require(handoff(job, anon, queue[anon], stamp, labels=True) == rr and
                read(job / "status.json")["state"] == "done", "原片、标注或交接不一致")
        if deep:
            checked = assessment.validate(job)
            require(checked["frames"] == queue[anon] and checked["tiles"] == rr["tiles"],
                    "标注或视频帧数不符")
            require(forecast(root / "sealed" / anon, root / "inbox" / anon, rr, deep=True) == item,
                    "三版输入或输出不一致")
    require(digest(root / "freeze.json") == stamp, "冻结清单变化")
    return dict(freeze=stamp, predictions=digest(root / "predictions.json"),
                renders=renders, rows=rows)


def verify(root):
    root = root.resolve()
    if (root / "opened.json").exists():
        completed = sealed(root / "report.json")
        opening = sealed(root / "opened.json")
        require(completed["opening"] == digest(root / "opened.json"), "开分记录不匹配")
        out = Path(opening["out"])
        require(digest(out / "files.json") == completed["files"] and
                sealed(out / "files.json") == inventory(out), "报告内容变化")
    else:
        unopened(root)
        opening = None
    batch = check_batch(root, deep=True)
    if opening:
        require(opening["batch"] == sha_json(batch), "解封后批次变化")
    return batch


# Offline audit. These functions operate on the sealed forecasts, never on
# newly generated decisions. Replays below are counterfactual checks only.
def prefix_checks(src, donor, games, payloads):
    require(src[0] != donor[0], "异盘拼接需要另一副墙")
    cuts = {}
    for i, name in enumerate(VERSIONS[1:], 1):
        for j, turn in enumerate(games[name]["turns"]):
            if not turn["ok"] or all(games[n]["turns"][j]["ok"] for n in VERSIONS[:i]):
                continue
            for field in ("source", "reported"):
                cuts.setdefault(turn[field], []).append((i, name, turn["frame"], field))
    checks = []
    for cut, requests in sorted(cuts.items()):
        short = decode(d.pictures(src, cut))
        other = decode(d.fork(src, donor, cut))
        for i, name, frame, field in requests:
            full = payloads[name]["stream"]
            a, b = short[i]["stream"], other[i]["stream"]
            ok = (len(a) == cut + 1 and len(b) == cut + 9 and
                  audit.prefix_invariance_check(full, a, b) is True)
            checks.append(dict(version=name, deadline=frame, field=field, cut=cut,
                               donor=donor[0].parent.name, suffix=len(b) - len(a),
                               original=sha_json(full[:cut+1]), truncated=sha_json(a),
                               fork=sha_json(b[:cut+1]), passed=ok))
            games[name]["prefix_checks"].append(ok)
    return checks


def fixed_regression():
    fixed = read(EVIDENCE / "ablation.json")["fixed_unstable"]
    frames = fixed["frames"]
    require(fixed["clip"] == FIXED and len(set(frames)) == len(frames) == 30, "回归帧不完整")
    runs = decode(d.pictures(FIXED_SOURCE))
    # The registered repeat/7 control is the T-missing Sichuan branch.
    result = dict(**fixed, missing="T", failed={}, blocked={})
    for name, run in zip(VERSIONS[1:], runs[1:], strict=True):
        records = run["book"]["records"]
        failed = [f for f in frames if any(records[f]["gates"]["T"][key]
                  for key in ("current_action_stable", "comparison_allowed"))]
        result["failed"][name] = failed
        result["blocked"][name] = len(frames) - len(failed)
    return result


def scenario(job, slot, scored):
    # Retain the historic four trigger definitions, including negative cases.
    checks = {name: public_challenges.inspect(job, slot, dict(turns=[
        dict(frame=t["frame"], candidate=t[name]) for t in scored["turns"]])) for name in VERSIONS}
    result = dict(checks["v23"], by_version=checks)
    viewer = scored["viewer"]
    events = read(job / "events.json")["events"]
    # Additional descriptive counts only. predict.Reader uses a 200 px²
    # projected area threshold for small faces. Ignore offscreen tiles.
    river, again = set(), []
    for e in events:
        if e["action"] == "PLAY":
            if e["code"] in river:
                again.append(dict(time=e["end"], code=e["code"], seat=e["seat"]))
            river.add(e["code"])
    small, occluded = [], []
    with (job / "frames.jsonl").open("rb") as fp:
        for line in fp:
            row = json.loads(line)
            faces = [t for t in row["tiles"] if t["surface"] == "face" and t["in_frame"] > 0]
            if any(t["zone"] == "hand" and t["seat"] == viewer and t["visible"] < t["in_frame"]
                   for t in faces):
                occluded.append(row["frame"])
            if any(t["zone"] == "meld" and t["seat"] != viewer and t["visible"] > 0
                   and cv2.contourArea(np.float32(t["quad_px"])) < 200
                   for t in faces):
                small.append(row["frame"])
    plays = [e for e in events if e["action"] == "PLAY"]
    result.update(repeated_river=again, small_meld_frames=small, occluded_hand_frames=occluded,
                  long_intervals=[[a["end"], b["end"]] for a, b in itertools.pairwise(plays)
                                  if b["end"] - a["end"] > 5])
    return result


def grade_one(root, anon, row, donor, versions):
    job = job_path(root, row)
    folder = root / "sealed" / anon
    src = source(root, anon)
    receipt = sealed(folder / "receipt.json")
    payloads = {version: read(folder / (arm + ".json.gz")) for arm, version in versions.items()}
    books = {n: payloads[n]["book"] for n in VERSIONS}
    scored = trials.score(job, books)
    group = "stress" if row["group"] == "stress" else "regular"
    scored.update(group=group, batch=row["group"])
    viewer, rule = scored["viewer"], scored["rule"]
    events = read(job / "events.json")["events"]
    real = trials.decisions(events, viewer, 5)
    require(scored["wall"] == row["wall"] and
            [t["frame"] for t in scored["turns"]] == [t["frame"] for t in real],
            "墙或截止帧分母错误")
    lack = next((e["code"] for e in events if e["action"] == "LACK" and e["seat"] == viewer), "")
    require(BRANCHES[lack] == rule + "-v1", "定缺或规则不符")
    truth = list(d.frame_truth(job, viewer))
    # cw.grade logs a repository-relative plan path. Keep a lexical relative
    # path even when the user chose a staging volume outside the repository.
    original = ROOT / os.path.relpath(job, ROOT) / "video.mp4"
    continuity = core.cw.grade(dict(payloads["v23"]["continuity"], cut=None),
                               (None, (original,), None, row["plan"]))
    valid = {x["revision"]["revision_id"] for x in continuity["openings"] + continuity["gaps"]
             if "revision" in x and not x["grade"]["false_positive"]}
    extra = {"late": {int(k): v for k, v in payloads["v23"]["late"].items()}}
    visual = core.visual_audit(extra, truth, events, viewer, rule)
    with gzip.open(src[1]) as fp:
        _, states, emitted, _, conflicts = trials.observations(fp.read(), ())
    games = {}
    base = payloads["v21"]["trace"]
    for name, book in books.items():
        payload = payloads[name]
        scored[name].update(input_sha256=receipt["input"],
                            unverified=trials.verify_transfers(events, viewer, book),
                            corrections=[dict(r, correct=core.correct(r, events, viewer, rule, valid))
                                         for rec in book["records"] for r in rec.get("receipts", [])
                                         if r.get("applied_frame") == rec["frame"]])
        g = games[name] = audit.scored_game(scored, "blind", name)
        rec = [dict(frame=r["frame"], **{name: r[rule]}) for r in book["records"]]
        inputs = ({name: states}, {name: conflicts}, emitted, rec, book["plays"])
        counts = trials.score_observed(job, group, False, inputs, (name,))["stats"][name]
        # Native public_stream carries no gates. The separately sealed
        # zero-revision trace supplies telemetry, never a substituted decision.
        frames = d.compare_frames(payload.get("trace", book), truth, rule, lack, base)
        if name == "v23":
            frames["false_visual"] = len(visual["errors"])
            frames["released_intervals"] = sum(x["released"] for x in continuity["physical_action_intervals"])
        g.update(vision=dict(counts), frame_audit=frames, evidence=payload["evidence"],
                 receipt=payload["receipt"], tracks_sha256=receipt["observations"], manual=False)
        matched = trials.match_plays(real, book["plays"])
        for t in g["turns"]:
            f = t["frame"]
            if t["ok"]:
                play = book["plays"][matched[f]]
                t["view_sha256"] = sha_json(play["candidates"][lack]["view"])
                require(book["records"][t["source"]]["segment"] == t["segment"] ==
                        book["records"][t["reported"]]["segment"] == book["records"][f]["segment"],
                        "比较跨段")
            elif t["status"] == "局面不符":
                raw = book["plays"][matched[f]]["candidates"][lack]["raw"]
                actual = trials.public(raw) + Counter(("hand", 0, c) for c in raw["hand"])
                t.update(missing=list((truth[f] - actual).elements()),
                         surplus=list((actual - truth[f]).elements()))
        audit.audit_turns(g)
    checks = prefix_checks(src, source(root, donor), games, payloads)
    result = dict(**row, anon=anon, seed=scored["seed"], rule=rule + "-v1", viewer=viewer,
                  games=games, actual=real, prefix_checks=checks, visual=visual,
                  continuity=continuity)
    if group == "stress":
        result["scenario"] = scenario(job, row["slot"], scored)
    return result


VISION = (("完整局面", "exact", "checkpoints"), ("四家牌河", "river_exact", "river_points"),
          ("本人手牌", "hand_exact", "hand_points"), ("四家副露", "meld_exact", "meld_points"),
          ("清晰弃牌按时报对", "right", "clear"), ("同种牌超量帧", "conflicts", "frames"),
          ("本人弃牌前全对", "exact_pre", "plays"), ("手牌与牌谱公开牌全对", "hand_record", "plays"),
          ("未暂停却记错公开牌", "unsafe", "unpaused"), ("比较输入错误或过晚", "wrong", "comparisons"))


def ratio(n, total):
    return dict(count=n, total=total, rate=n/total if total else None)


def paired(before, after):
    m = audit.compare(before, after)
    # Both lists follow the registered selection order. Do not break ties by
    # randomized playback ID, seed hash, completion time or lexical batch name.
    net = {g["wall"]: m["by_wall"][g["wall"]]["delta_vs_v21"] for g in before}
    best = max(net, key=net.get)
    return dict(net=m["delta_vs_v21"], helped=m["helped_games"], added=m["added_turns"],
                lost=m["lost_v21_turns"], by_wall=net, removed_wall=best,
                without_best=m["delta_vs_v21"] - net[best])


def metrics(rows):
    by_name = {n: [r["games"][n] for r in rows] for n in VERSIONS}
    ref = by_name["v21"]
    out = {}
    for i, (name, games) in enumerate(by_name.items()):
        m = audit.compare(ref, games)
        counts = core.sum_counters(g["vision"] for g in games)
        frames = core.sum_counters(g["frame_audit"] for g in games)
        require(counts["plays"] == m["turns"] and counts["frames"] == frames["frames"],
                "视觉检查与逐手、逐帧分母不符")
        fixed = d.fixed_pairs(ref, games)
        checks = [dict(c, wall=r["wall"]) for r in rows for c in r["prefix_checks"] if c["version"] == name]
        comparisons = {v: paired(by_name[v], games) for v in VERSIONS[:2]}
        red = {k: m[k] for k in ("wrong_or_late", "unpaused_public_error", "false_correction",
                                "unverified_transfers", "changed_after_report")}
        red.update({k: frames[k] for k in ("wrong_removal_frames", "stable_error", "allowed_error",
                                           "false_visual", "released_intervals")})
        red["wrong_or_late"] = max(red["wrong_or_late"], counts["wrong"])
        red["unpaused_public_error"] = max(red["unpaused_public_error"], counts["unsafe"])
        additions = set()
        for v in VERSIONS[:i]:
            red["lost_" + v] = len(comparisons[v]["lost"])
            additions.update(map(tuple, comparisons[v]["added"]))
        red["prefix_failed"] = sum(not c["passed"] for c in checks)
        expected = Counter((w, f, k) for w, f in additions for k in ("source", "reported"))
        actual = Counter((c["wall"], c["deadline"], c["field"]) for c in checks)
        red["prefix_missing"] = (expected - actual).total() + (actual - expected).total()
        out[name] = dict(games=len(games), auto_ok=m["auto_ok"], turns=m["turns"],
                         strict_rate=m["auto_ok"]/m["turns"],
                         at_least_65=100*m["auto_ok"] >= 65*m["turns"],
                         first_gap_counts=m["first_gap_counts"], paired=comparisons,
                         fixed_paused=fixed, recovery={k: ratio(fixed[k], fixed["anchors"])
                             for k in ("next_turn_recovered", "within_3_recovered")},
                         vision=dict(counts), ten={label: ratio(counts[k], counts[total])
                                                 for label, k, total in VISION},
                         frame_audit=dict(frames), prefix_cuts=len(checks), red_lines=red)
    return out


def summarize(rows, fixed):
    regular = [r for r in rows if r["group"] != "stress"]
    groups = dict(all=rows, regular=regular)
    for g, _, _ in GROUPS:
        groups[g] = [r for r in rows if r["group"] == g]
    for field in ("rule", "viewer"):
        for value in sorted({r[field] for r in regular}):
            groups[f"{field}-{value}"] = [r for r in regular if r[field] == value]
    report = {k: metrics(sample) for k, sample in groups.items() if sample}
    report["by_clip"] = {r["clip"]: metrics([r]) for r in rows}
    target = report["regular"]["v23"]
    pair = target["paired"]["v21"]
    failures = []
    if not target["at_least_65"]:
        failures.append("常规不足 65%")
    if pair["net"] <= 0:
        failures.append("相对 V21 无净增")
    if pair["without_best"] <= 0:
        failures.append("去最佳盘后无净增")
    for name in VERSIONS:
        for key, count in report["all"][name]["red_lines"].items():
            if count:
                failures.append(f"{name} {key} × {count}")
        if name != "v21" and fixed["blocked"][name] != 30:
            failures.append(name + " 固定回归未全部拦截")
    return dict(**report, fixed_unstable=fixed, failures=failures, passed=not failures,
                default_changed=False, excluded_count=326, excluded_intersection=0,
                prefix_checks=[dict(clip=r["clip"], **c) for r in rows for c in r["prefix_checks"]])


def formatted(v):
    return (f"{v['count']}/{v['total']}（{v['rate']:.1%}）" if v["total"] else "无机会")


def markdown(report, scenarios):
    verdict = "通过" if report["passed"] else "未通过"
    lines = ["# 明局 V23 统一独立盲测", "", f"**{verdict}**　V14 默认入口保持不变。",
             "、".join(report["failures"]), "",
             "主指标按墙与本人普通弃牌截止帧配对。取证最晚为 ceil(5 × PLAY.time) − 1，首报允许晚于截止。"
             "未定位、无候选、暂停和迟到均保留。专项单列，未触发也保留。", "",
             "|分组|盘|V21|V22|V23|V23 较 V21 净增 / 获益盘 / 去最佳盘|较 V22|",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for key in ("regular", "rounds", "repeat", "rule-cs-v1", "rule-sc-v1",
                *(f"viewer-{i}" for i in range(4)), "stress"):
        if key not in report:
            continue
        row = report[key]
        scores = [formatted(ratio(v["auto_ok"], v["turns"])) for v in row.values()]
        deltas = [f"{x['net']:+} / {x['helped']} / {x['without_best']:+}"
                  for x in row["v23"]["paired"].values()]
        lines.append("|" + "|".join([key, str(row["v23"]["games"]), *scores, *deltas]) + "|")
    lines += ["", "## 常规视觉十项与固定 V21 暂停恢复", "",
              "|指标|V21|V22|V23|", "|---|---:|---:|---:|"]
    for group in ("ten", "recovery"):
        for label in report["regular"]["v21"][group]:
            title = {"next_turn_recovered": "下一手恢复", "within_3_recovered": "三手内恢复"}.get(label, label)
            lines.append("|" + title + "|" + "|".join(
                formatted(report["regular"][v][group][label]) for v in VERSIONS) + "|")
    lines += ["", "## 全片安全与回归", "",
              "|版本|错或迟|漏停|误修订|未证实消费|河牌误减帧|错稳定|错允许|已报变化|丢失 V21 / V22|前缀失败 / 检查|固定拦截|",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, m in report["all"].items():
        red = m["red_lines"]
        cells = [str(red[k]) for k in ("wrong_or_late", "unpaused_public_error", "false_correction",
                 "unverified_transfers", "wrong_removal_frames", "stable_error", "allowed_error",
                 "changed_after_report")]
        cells += [f"{red.get('lost_v21', '—')} / {red.get('lost_v22', '—')}",
                  f"{red['prefix_failed']} / {m['prefix_cuts']}",
                  str(report["fixed_unstable"]["blocked"].get(name, "—"))]
        lines.append("|" + name + "|" + "|".join(cells) + "|")
    lines += ["", "## 专项触发核查", ""]
    for s in scenarios:
        lines.append(f"- 槽 {s['slot']}　{s['clip']}　" + ("触发" if s["triggered"] else "未触发") +
                     f"。小副露 {len(s['small_meld_frames'])} 帧，同名再次落河 {len(s['repeated_river'])} 次，"
                     f"长间隔 {len(s['long_intervals'])} 次，手牌遮挡 {len(s['occluded_hand_frames'])} 帧。")
    lines += ["", "专项触发按 public_challenges.inspect 原定义。补充统计采用可见副露牌面投影小于 200 平方像素、"
              "同名重复弃牌、相邻弃牌落地间隔超过 5 秒、本人手牌画内采样点部分或全部受遮挡。",
              "", "逐手未覆盖原因见 [turns.csv](turns.csv)，逐盘分项、获益与丢失、前缀证据见 "
              "[scored-summary.json](scored-summary.json)。去最佳盘并列时按第一批、第二批、槽号升序。"
              "结论仅限本选样条件下的合成片，实拍、安卓资源、实时到达和牌力另验。", ""]
    return "\n".join(lines)


def inventory(out):
    return {p.name: digest(p) for p in sorted(out.iterdir()) if p.name != "files.json"}


def export(root, out, batch, rows, summary):
    scenarios = [dict(clip=r["clip"], seed=r["seed"], **r["scenario"]) for r in rows if "scenario" in r]
    for name in ("selection.json", "freeze.json", "predictions.json"):
        publish(out / name, (root / name).read_bytes())
    save(out / "render-receipts.json", batch["renders"])
    save(out / "scored-summary.json", summary)
    save(out / "games.json.gz", rows)
    save(out / "scenarios.json", scenarios)
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["批次", "槽号", "片号", "匿名片号", "墙", "种子", "规则", "机位", "截止", "实际弃牌"] +
                    [n + k for n in VERSIONS for k in ("状态", "取证", "首报", "原因", "比较输入摘要")])
    for r in rows:
        for i, t in enumerate(r["actual"]):
            values = [r[k] for k in ("group", "slot", "clip", "anon", "wall", "seed", "rule", "viewer")]
            values += [t["frame"], t["code"]]
            for g in r["games"].values():
                u = g["turns"][i]
                status = "合格" if u["ok"] else audit.PAUSED if u["status"] == audit.MATCH else u["status"]
                values += [status, u["source"], u["reported"], u["blocked"], u.get("view_sha256")]
            writer.writerow(values)
    publish(out / "turns.csv", stream.getvalue().encode("utf-8-sig"))
    publish(out / "README.md", markdown(summary, scenarios).encode())
    save(out / "files.json", inventory(out))


def report(root, out):
    root, out = root.resolve(), out.resolve()
    require(not out.exists() or (out.is_dir() and not any(out.iterdir())), "禁止覆盖报告")
    unopened(root)
    batch = verify(root)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "report"
        stage.mkdir()
        # Atomic single-use latch before looking up any deadline or scoring.
        save(root / "opened.json", dict(batch=sha_json(batch), out=str(out)))
        control = sealed(root / "control.json")
        ids = list(batch["rows"])
        results = {}
        for i, (anon, row) in enumerate(batch["rows"].items()):
            donor = ids[(i + 1) % len(ids)]
            results[row["clip"]] = grade_one(root, anon, row, donor, control["versions"])
            print("audited", anon, flush=True)
        rows = [results[r["clip"]] for r in sealed(root / "selection.json")]
        summary = summarize(rows, fixed_regression())
        require(check_batch(root, deep=False) == batch, "开分期间发生漂移")
        summary["control"] = control
        export(root, stage, batch, rows, summary)
        stage.rename(out)
        save(root / "report.json", dict(opening=digest(root / "opened.json"), files=digest(out / "files.json")))
    print("通过" if summary["passed"] else "未通过", out)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for fn in (prepare, freeze, render, predict, verify, report):
        cmd = sub.add_parser(fn.__name__)
        cmd.add_argument("--root", required=True, type=Path)
        if fn is render:
            cmd.add_argument("--workers", type=int, default=1)
            cmd.add_argument("--clips", nargs="+")
        elif fn is predict:
            cmd.add_argument("--watch", action="store_true")
            cmd.add_argument("--poll", type=float, default=15)
        elif fn is report:
            cmd.add_argument("--out", required=True, type=Path)
        cmd.set_defaults(run=fn)
    args = vars(parser.parse_args())
    command, fn = args.pop("command"), args.pop("run")
    value = fn(**args)
    if command == "verify":
        print("verified", len(value["rows"]), "clips", 3 * len(value["rows"]), "receipts", value["freeze"])


if __name__ == "__main__":
    main()
