"""Blender test. Check visible backs against first mesh hits, independent of the label sampler."""

import json
import os
import sys
from pathlib import Path

import numpy as np
from mathutils import Vector

job = Path(sys.argv[sys.argv.index("--") + 1]).resolve()
os.environ.update(MINGJU_SHOT=str(job / "plan.json"), SIZE="100", SAMPLES="1")
sys.path.insert(0, str(Path("brain/virtual").resolve()))
import labels
import scene
from motion import pov

settings = json.loads((job / "settings.json").read_text())
w, h, fps = settings["format"]
s = scene.s
s.render.resolution_x = labels.W = w
s.render.resolution_y = labels.Hpx = h
s.render.resolution_percentage = 100
s.render.fps = fps
tested = 0
errors = []
for f in (round(3 * fps), round(10 * fps), round(32 * fps)):
    if f >= settings["frames"]:
        continue
    r = labels.sample(f, fps, settings["start"])
    camera, T = pov(settings["start"] + f / fps)
    eye = Vector(camera)
    dg = scene.b.context.evaluated_depsgraph_get()
    # For fully exposed backs, compare the projected centre of the real
    # coloured cap with its annotated centre via the diagonals of the quad.
    for t in r["tiles"]:
        if t["surface"] != "back" or t["visible"] != 80:
            continue
        k = t["id"]
        q = np.column_stack((t["quad_px"], np.ones(4)))
        mid = np.cross(np.cross(q[0], q[2]), np.cross(q[1], q[3]))
        u, v = mid[:2] / mid[2]
        scale = w * scene.cd.lens / scene.cd.sensor_width
        ray = Vector(T @ np.array([(u - w / 2) / scale, (h / 2 - v) / scale, -1.0]))
        ray.normalize()
        hit, point, _, _, obj, _ = s.ray_cast(dg, eye + ray * scene.cd.clip_start, ray)
        if not hit or obj != scene.tiles[k][1]:
            raise AssertionError(f"第 {f} 帧，#{k} 的首个命中物体不是该牌的牌背")
        # Ray hits the rendered surface, whose centre must be the centre of the quad.
        local = obj.matrix_world.inverted() @ point
        errors.append(float(np.hypot(local.x, local.z)))
        tested += 1
if tested < 10 or max(errors) > 0.02:
    raise AssertionError((tested, max(errors, default=None)))
print(
    "BACK_PROJECTION",
    json.dumps(
        {"style": scene.variant["style"], "tested": tested, "max_error_cm": max(errors)}
    ),
)
