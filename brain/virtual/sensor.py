"""Optional local stress copy of a rendered video. Retain presentation time on missed frames."""

import argparse
import json
import math
import os
import random
import shutil
import subprocess as sp
from pathlib import Path
import cv2
import numpy as np
from generate import read, check, write


def stress(job, seed, drop, blur, exposure, crf):
    if not (0 <= drop < 1 and 0 <= blur <= 1 and 0 <= exposure <= 1 and 0 <= crf <= 51):
        raise ValueError("参数范围错误")
    spec = read(job / "settings.json")
    width, height, fps = spec["format"]
    out = job / f"sensor-{seed}-{drop}-{blur}-{exposure}-{crf}"
    out.mkdir(exist_ok=True)
    rand = random.Random(seed)
    cap = cv2.VideoCapture(str(job / "video.mp4"))
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-s",
        f"{width}x{height}",
        "-pixel_format",
        "bgr24",
        "-framerate",
        str(fps),
        "-i",
        "pipe:0",
        "-an",
        "-pix_fmt",
        "yuv420p",
        "-c:v",
        "libx264",
        "-crf",
        str(crf),
        "-movflags",
        "+faststart",
        str(out / "tmp.mp4"),
    ]
    prev = None
    brightness = 0
    dropped = 0
    try:
        with (
            sp.Popen(cmd, stdin=sp.PIPE) as enc,
            (job / "frames.jsonl").open() as rows,
            (out / "frames.tmp").open("w") as fp,
        ):
            for i, raw in enumerate(rows):
                if i % fps == 0 and shutil.disk_usage(out).free < 16 * 1024**3:
                    raise RuntimeError("磁盘空间不足")
                ok, im = cap.read()
                if not ok:
                    raise ValueError("源视频帧缺失")
                freeze = i > 0 and rand.random() < drop
                row = json.loads(raw)
                if freeze:
                    dropped += 1
                    src = last
                else:
                    # A short directional box filter follows the measured inter-frame
                    # camera rotation. Local object motion is not modelled by the filter.
                    T = np.asarray(row["camera_to_world"])
                    radius = 0
                    if prev is not None and blur:
                        ray = prev.T @ T[:, 2]
                        dx, dy = np.array([ray[0], -ray[1]]) * width * 0.60 * blur
                        radius = min(14, round(math.hypot(dx, dy) / 2))
                        if radius:
                            angle = math.atan2(dy, dx)
                            u = round(radius * math.cos(angle))
                            v = round(radius * math.sin(angle))
                            kernel = np.zeros((radius * 2 + 1,) * 2, np.float32)
                            cv2.line(
                                kernel,
                                (radius - u, radius - v),
                                (radius + u, radius + v),
                                1,
                            )
                            im = cv2.filter2D(im, -1, kernel / kernel.sum())
                    prev = T
                    brightness = 0.80 * brightness + 0.20 * exposure * max(
                        -0.45, min(0.45, 115 / max(1, float(im[::20, ::20].mean())) - 1)
                    )
                    im = cv2.convertScaleAbs(im, alpha=1 + brightness)
                    last = src = dict(
                        row,
                        source_frame=i,
                        blur_radius=radius,
                        exposure_scale=round(1 + brightness, 6),
                    )
                    pixels = im.tobytes()
                enc.stdin.write(pixels)
                fp.write(
                    json.dumps(
                        dict(src, frame=i, t_ms=row["t_ms"], held=freeze),
                        separators=(",", ":"),
                    )
                    + "\n"
                )
            enc.stdin.close()
            if enc.wait() or not check(out / "tmp.mp4", spec["frames"], spec["format"]):
                raise RuntimeError("传感器试片未通过校验")
    finally:
        cap.release()
    (out / "tmp.mp4").replace(out / "video.mp4")
    (out / "frames.tmp").replace(out / "frames.jsonl")
    write(
        out / "settings.json",
        dict(
            spec,
            seed=seed,
            held=dropped,
            drop=drop,
            blur=blur,
            exposure=exposure,
            crf=crf,
        ),
    )
    shutil.copyfile(job / "events.json", out / "events.json")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("job", type=Path)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--drop", type=float, default=0.06)
    p.add_argument("--blur", type=float, default=0.28)
    p.add_argument("--exposure", type=float, default=0.35)
    p.add_argument("--crf", type=int, default=28)
    args = p.parse_args()
    print(stress(**vars(args)))
