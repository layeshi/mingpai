"""Generate balanced rows of face-up tiles under the studio's perspective and lighting."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def prepare(root, out, frames):
    from action_rounds import build, split, wall_id

    for style in ("jade", "ocean"):
        record = next(
            r
            for r in json.loads((root / "manifest.json").read_text())["walls"]
            if r["split"] == "train" and r["config"]["style"] == style
        )
        plan = build(record["config"])
        wall = wall_id(plan["record"]["wall"])
        if wall != record["wall"] or split(wall) != "train":
            raise ValueError("非训练牌墙")
        folder = out.resolve() / style
        folder.mkdir(parents=True, exist_ok=True)
        job = folder / "plan.json"
        job.write_text(json.dumps(plan))
        subprocess.run(
            [
                "blender",
                "-b",
                "--factory-startup",
                "--python-exit-code",
                "1",
                "-P",
                str(Path(__file__).resolve()),
                "--",
                str(frames),
            ],
            env=dict(os.environ, MINGJU_SHOT=str(job), SAMPLES="5", SIZE="100"),
            check=True,
        )


def shoot(frames):
    import math
    import random
    import shutil

    import numpy as np

    sys.path.insert(0, str(Path("brain/virtual").resolve()))
    from scene import (
        BACK_CENTER,
        B,
        D,
        H,
        Matrix,
        b,
        cam,
        camera,
        cd,
        code,
        rot,
        rx,
        s,
        tiles,
    )

    dest = Path(os.environ["MINGJU_SHOT"]).parent
    rng = random.Random(8243 + int(dest.name == "ocean"))
    w, h = 608, 400
    s.render.resolution_x, s.render.resolution_y = w, h
    s.render.resolution_percentage = 100
    for obj in s.objects:
        if obj.type == "MESH" and obj.data.uv_layers.get("Map"):
            obj.hide_render = True
    ids = list(tiles)
    for n in range(frames):
        if shutil.disk_usage(dest).free < 16 * 1024**3:
            raise RuntimeError("空间不足")
        rng.shuffle(ids)
        yaw = rng.uniform(-0.92, 0.92)
        angle = (n % 4) * math.pi / 2 + yaw
        rotation = rot(angle)
        basis = rotation @ rx(-math.pi / 2)
        z = rng.uniform(37, 49)
        distance = rng.uniform(63, 94)
        target = np.array([rng.uniform(-7, 7), rng.uniform(-7, 7), 3.0])
        eye = np.array([0, -distance, z])
        camera(
            eye,
            target,
            lens=cd.sensor_width * rng.uniform(560, 675) / w,
            roll=rng.uniform(-7, 7),
        )
        pose = np.array(cam.matrix_world)[:3, :3]
        f = w * cd.lens / cd.sensor_width
        records = []
        gap = rng.uniform(0.01, 0.20)
        for slot, i in enumerate(ids):
            row, col = divmod(slot, 12)
            pos = rotation @ np.array(
                [(col - 5.5) * (D + gap), (row - 4) * (H + 0.21), B / 2 + 0.5]
            )
            for obj, offset in zip(tiles[i], [-0.19, BACK_CENTER], strict=True):
                obj.location = pos + basis[:, 1] * offset
                obj.rotation_euler = Matrix(basis).to_euler()
            points = (
                pos
                - B / 2 * basis[:, 1]
                + np.asarray([[-1, 1], [1, 1], [1, -1], [-1, -1]])
                @ np.asarray([D / 2 * basis[:, 0], H / 2 * basis[:, 2]])
            )
            q = (points - eye) @ pose
            xy = q[:, :2] * np.array([-f, f]) / q[:, 2:3] + [w / 2, h / 2]
            if (xy >= 1).all() and (xy < [w - 1, h - 1]).all():
                records.append({"quad": xy.round(3).tolist(), "code": code(i)})
        target = dest / f"{n:04d}.jpg"
        if not target.is_file():
            s.render.filepath = str(target)
            b.ops.render.render(write_still=True)
        target.with_suffix(".json").write_text(json.dumps(records))
        print("BOARD", dest.name, n, len(records), flush=True)


if __name__ == "__main__":
    if "bpy" in sys.modules:
        shoot(int(sys.argv[sys.argv.index("--") + 1]))
    else:
        cli = argparse.ArgumentParser(description=__doc__)
        cli.add_argument("root", type=Path)
        cli.add_argument("out", type=Path)
        cli.add_argument("--frames", type=int, default=144)
        prepare(**vars(cli.parse_args()))
