"""Local video jobs. Outputs are independent of the developer's reference clip."""

import argparse, json, os, math, shutil, subprocess as sp, sys, time, uuid, fcntl
from pathlib import Path
from plan import ROOT, build, new_seed

JOBS = ROOT / "outputs/virtual-table/runs"
FORMATS = {"full": [1920, 1080, 30], "small": [1280, 720, 15], "proof": [768, 432, 8]}


def read(f):
    return json.loads(f.read_text())


def write(f, data):
    tmp = f.with_name("." + f.name + "." + uuid.uuid4().hex)
    tmp.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    tmp.replace(f)


def window(plan, quality, start, length):
    dur = plan["duration"]
    start = float(start)
    length = float(length)
    if quality not in FORMATS or not 0 <= start < dur or not 0 <= length <= 3600:
        raise ValueError("片段范围或画质无效")
    fmt = FORMATS[quality]
    n = round(min(length or dur, dur - start) * fmt[2])
    if n < 1:
        raise ValueError("片段过短")
    return dict(quality=quality, format=fmt, frames=n, start=start, length=n / fmt[2])


def create(plan, settings):
    job = JOBS / uuid.uuid4().hex[:16]
    job.mkdir(parents=True)
    write(job / "plan.json", plan)
    write(job / "settings.json", settings)
    cfg = plan["config"]
    start = settings["start"]
    stop = start + settings["length"]
    events = []
    for e in plan["events"]:
        if e["time"] >= stop or e["end"] < start:
            continue
        events.append(
            dict(
                e,
                time=round(e["time"] - start, 6),
                end=round(e["end"] - start, 6),
                game_time=e["time"],
            )
        )
    write(
        job / "events.json",
        dict(
            config=cfg,
            game_id=plan["record"]["id"],
            source_start=start,
            video=settings,
            events=events,
        ),
    )
    write(job / "record.json", plan["record"])
    write(
        job / "status.json",
        dict(
            id=job.name,
            state="queued",
            rule=cfg["rule"],
            rule_version=plan["record"]["version"],
            policy=cfg.get("policy", "B11"),
            seed=cfg["seed"],
            created=time.time(),
            total=settings["frames"],
            done=0,
            **settings,
        ),
    )
    return job


def update(job, **values):
    info = read(job / "status.json")
    write(job / "status.json", {**info, **values})


def run(*cmd):
    sp.run(cmd, check=True, cwd=ROOT)


def check(path, n, fmt):
    if not path.is_file():
        return False
    r = sp.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=width,height,nb_frames,r_frame_rate",
            "-of",
            "json",
            path,
        ],
        capture_output=True,
    )
    if r.returncode:
        return False
    v = json.loads(r.stdout)["streams"]
    return len(v) == 1 and [
        v[0]["width"],
        v[0]["height"],
        v[0]["r_frame_rate"],
        v[0].get("nb_frames"),
    ] == [*fmt[:2], str(fmt[2]) + "/1", str(n)]


def work(job):
    settings = read(job / "settings.json")
    total = settings["frames"]
    fmt = settings["format"]
    fps = fmt[-1]
    update(job, state="running", error="")
    if not (ROOT / "build/virtual/ocean/T1.png").exists():
        run(sys.executable, "brain/virtual/patterns.py")
    if not (
        ROOT / "build/virtual/assets/system/packs/makehuman_system_assets.json"
    ).exists():
        raise ValueError("人物素材未准备，请运行 prepare.py")
    chunks = []
    chunk_size = 2 * fps if fps >= 15 else 4 * fps
    for i in range(0, total, chunk_size):
        last = min(total, i + chunk_size)
        video = job / f"part{i:06d}.mp4"
        annotations = video.with_suffix(".jsonl")
        chunks.append(video)
        if check(video, last - i, fmt) and annotations.is_file():
            continue
        if shutil.disk_usage(job).free < 16 * 1024**3:
            (job / "pause").touch()
        if (job / "pause").exists():
            return update(
                job,
                state="paused",
                error="空间不足" if shutil.disk_usage(job).free < 16 * 1024**3 else "",
            )
        env = dict(
            os.environ,
            MINGJU_SHOT=str(job / "plan.json"),
            SAMPLES="3" if fmt[2] == 8 else "5",
            SIZE="100",
        )
        with (
            (job / "render.log").open("a") as log,
            sp.Popen(
                [
                    "blender",
                    "-b",
                    "--factory-startup",
                    "--python-exit-code",
                    "1",
                    "-P",
                    "brain/virtual/shoot.py",
                    "--",
                    str(i),
                    str(last),
                ],
                cwd=ROOT,
                env=env,
                stdout=sp.PIPE,
                stderr=sp.STDOUT,
                text=True,
            ) as proc,
        ):
            for line in proc.stdout:
                log.write(line)
                if line.startswith("RENDERED "):
                    update(job, done=int(line.split()[1]) + 1)
            if proc.wait():
                raise RuntimeError("渲染失败，请查看任务目录 render.log")
        if (job / "pause").exists():
            return update(
                job,
                state="paused",
                error="空间不足" if shutil.disk_usage(job).free < 16 * 1024**3 else "",
            )
        tmp = job / "encode.mp4"
        run(
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-framerate",
            str(fps),
            "-start_number",
            str(i),
            "-i",
            job / "%06d.jpg",
            "-frames:v",
            str(last - i),
            "-vf",
            "scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "15",
            tmp,
        )
        if not check(tmp, last - i, fmt):
            raise RuntimeError("分段校验失败")
        with annotations.open("w") as f:
            for k in range(i, last):
                row = read(job / f"{k:06d}.json")
                if row["frame"] != k or len(row["tiles"]) != 108:
                    raise ValueError("标注帧不完整")
                f.write(json.dumps(row, separators=(",", ":")) + "\n")
        tmp.replace(video)
        for k in range(i, last):
            for ext in ("json", "jpg"):
                (job / f"{k:06d}.{ext}").unlink()
        update(job, done=last)
    (job / "parts.txt").write_text("".join("file '" + f.name + "'\n" for f in chunks))
    tmp = job / "final.mp4"
    run(
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "concat",
        "-safe",
        "1",
        "-i",
        job / "parts.txt",
        "-c",
        "copy",
        "-movflags",
        "+faststart",
        tmp,
    )
    if not check(tmp, total, fmt):
        raise RuntimeError("成片校验失败")
    with (job / "frames.tmp").open("wb") as dst:
        for f in chunks:
            with f.with_suffix(".jsonl").open("rb") as src:
                shutil.copyfileobj(src, dst)
    (job / "frames.tmp").replace(job / "frames.jsonl")
    tmp.replace(job / "video.mp4")
    update(job, state="done", done=total)
    for f in chunks:
        f.unlink(missing_ok=True)
        f.with_suffix(".jsonl").unlink(missing_ok=True)


def render(job):
    with (JOBS / "render.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if read(job / "status.json")["state"] == "done":
            return
        try:
            work(job)
        except Exception as e:
            update(job, state="failed", error=str(e))
            raise


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--rule", choices=["cs", "cs-v2", "cs-v1", "sc"], default="cs")
    p.add_argument("--policy", choices=["CS2", "mixed", "B11", "B14"])
    for k in ("seed", "motion", "camera", "visual"):
        p.add_argument("--" + k, type=int)
    p.add_argument("--seat", type=int, default=0)
    for k in ("room", "light", "style"):
        p.add_argument("--" + k, default="random")
    p.add_argument("--layout", default="natural")
    p.add_argument("--count", type=int, default=1)
    p.add_argument("--quality", choices=FORMATS, default="full")
    p.add_argument("--start", type=float)
    p.add_argument("--length", type=float, default=15)
    p.add_argument("--record", type=Path)
    p.add_argument("--resume")
    p.add_argument("--plan-only", action="store_true")
    a = p.parse_args()
    if a.resume:
        if len(a.resume) != 16 or not all(v in "0123456789abcdef" for v in a.resume):
            p.error("任务编号无效")
        job = JOBS / a.resume
        (job / "pause").unlink(missing_ok=True)
        render(job)
    else:
        previous = None
        for j in range(a.count):
            user = vars(a).copy()
            for k in ("seed", "motion", "visual", "camera"):
                if user[k] != None:
                    user[k] = (user[k] + j) % 2**31
            source = read(a.record) if a.record else None
            if source:
                user["rule"] = source["rule"]
            plan = build(user, source)
            while set(plan["config"]["cast"]) == previous:
                user["visual"] = (plan["config"]["visual"] + 1) % 2**31
                plan = build(user, source)
            previous = set(plan["config"]["cast"])
            start = (
                a.start
                if a.start != None
                else (min(33, plan["duration"] / 3) if a.length else 0)
            )
            job = create(plan, window(plan, a.quality, start, a.length))
            print(job, flush=True)
            if not a.plan_only:
                render(job)
