"""Render, check and resume 15 one-second segments of the same continuous take."""

from pathlib import Path
import json, subprocess as sp, os, sys, shutil, hashlib
from motion import root

base = root / "build/virtual"
output = root / "outputs/virtual-table"
output.mkdir(parents=True, exist_ok=True)
os.chdir(root)


def run(*args):
    sp.run(args, check=True)


def check(file, n):
    if not file.exists():
        return False
    info = sp.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=width,height,nb_frames,r_frame_rate",
            "-of",
            "json",
            file,
        ]
    )
    v = json.loads(info)["streams"][0]
    return (v["width"], v["height"], v["r_frame_rate"], int(v["nb_frames"])) == (
        1920,
        1080,
        "30/1",
        n,
    )


def render():
    run(sys.executable, "brain/virtual/faces.py")
    files = [
        "brain/virtual/" + n + ".py"
        for n in ("people", "motion", "scene", "faces", "sample")
    ] + ["src/base.py", "src/mats.py", "brain/fixtures/regional/cs.json"]
    version = hashlib.sha256(b"".join(Path(f).read_bytes() for f in files)).hexdigest()[
        :12
    ]
    dest = base / ("shot-" + version)
    dest.mkdir(exist_ok=True)
    print(dest, flush=True)
    paths = []
    for pos in range(0, 450, 30):
        file = dest / f"s{pos:04d}.mp4"
        paths.append(file)
        if check(file, 30):
            continue
        if shutil.disk_usage(dest).free < 16 * 1024**3:
            raise RuntimeError("低磁盘空间，释放空间后重跑即可续做")
        env = dict(
            os.environ,
            SAMPLES="5",
            SIZE="100",
            TAKE=dest.name,
            FRAMES=",".join(map(str, range(pos, pos + 30))),
        )
        sp.run(
            [
                "blender",
                "-b",
                "--factory-startup",
                "--python-exit-code",
                "1",
                "-P",
                "brain/virtual/scene.py",
            ],
            env=env,
            check=True,
        )
        tmp = dest / "encoding.mp4"
        run(
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-framerate",
            "30",
            "-start_number",
            str(pos),
            "-i",
            str(dest / "%04d.jpg"),
            "-frames:v",
            "30",
            "-vf",
            "scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "15",
            "-an",
            tmp,
        )
        if not check(tmp, 30):
            raise RuntimeError("segment")
        tmp.replace(file)
        for i in range(pos, pos + 30):
            (dest / f"{i:04d}.jpg").unlink()
    manifest = dest / "concat.txt"
    manifest.write_text("".join("file '" + f.name + "'\n" for f in paths))
    tmp = dest / "joined.mp4"
    run(
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        manifest,
        "-c",
        "copy",
        "-movflags",
        "+faststart",
        tmp,
    )
    if not check(tmp, 450):
        raise RuntimeError("duration or frame count")
    tmp.replace(output / "changsha.mp4")
    print("COMPLETE", version, flush=True)


if __name__ == "__main__":
    render()
