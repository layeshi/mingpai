"""Sample occlusion in the evaluated scene, with the same pose and lens as the renderer."""

import os
import sys
import json
import time
from pathlib import Path

sys.path.insert(0, str(Path("brain/virtual").resolve()))
if __name__ == "__main__":
    os.environ.update(FRAMES="0", TAKE="calibration", SAMPLES="2", SIZE="25")
import scene as shot
from motion import *
from mathutils import Vector
from itertools import product

W, Hpx = 1920, 1080
out = root / "outputs/virtual-table"
out.mkdir(exist_ok=True, parents=True)
events = [
    {
        "time": 4.2,
        "end": 5.39,
        "seat": 3,
        "action": "PLAY",
        "tiles": [nine],
        "code": "W9",
    },
    {
        "time": 6.74,
        "end": 10.23,
        "seat": 0,
        "action": "PENG",
        "tiles": [nine, *pair],
        "code": "W9",
        "from": 3,
    },
    {
        "time": 11.64,
        "end": 12.83,
        "seat": 0,
        "action": "PLAY",
        "tiles": [bamboo],
        "code": "T9",
    },
]


def sample(frame, fps=30, offset=0.0):
    t = frame / fps + offset
    shot.animate(t)
    dg = shot.b.context.evaluated_depsgraph_get()
    camera, T = pov(t)
    eye = Vector(camera)
    f = W * shot.cd.lens / shot.cd.sensor_width

    def project(p):
        q = (p - camera) @ T
        return q[..., 0:2] * np.array([-f, f]) / np.minimum(-0.001, q[..., 2:3]) + [
            W / 2,
            Hpx / 2,
        ]

    # First hit on each tile broad side. Blender accounts for hands and intervening tiles.
    result = []
    for i in range(108):
        seat, zone, p = state(i, t)
        R = rot(p[4]) @ rx(p[3])
        rel = R.T @ (camera - p[:3])
        side = -1 if rel[1] < 0 else 1
        # The ocean body is shorter, but its coloured cap still ends at 1.11 cm.
        # Rays to the nominal body plane would intersect the tile's own cap.
        depth = B / 2 if side < 0 else shot.BACK_CENTER + shot.BACK_DEPTH / 2
        cen = p[:3] + side * depth * R[:, 1]
        quad = project(
            cen
            + np.array([[-1, 1], [1, 1], [1, -1], [-1, -1]])
            @ np.array([R[:, 0] * D / 2, R[:, 2] * H / 2])
        )
        points = cen + grid @ np.array([R[:, 0], R[:, 2]])
        xy = project(points)
        inside = (
            (xy[:, 0] >= 0)
            & (xy[:, 0] < W)
            & (xy[:, 1] >= 0)
            & (xy[:, 1] < Hpx)
            & (((points - camera) @ T[:, 2]) < -shot.cd.clip_start)
        )
        count = int(inside.sum())
        v = 0
        if abs(rel[1]) > depth and count:
            for pt in points[inside]:
                ray = Vector(pt) - eye
                dist = ray.length
                ray.normalize()
                if not shot.s.ray_cast(
                    dg,
                    eye + ray * shot.cd.clip_start,
                    ray,
                    distance=dist - shot.cd.clip_start - 0.012,
                )[0]:
                    v += 1
        result.append(
            dict(
                id=i,
                code=code(i),
                seat=seat,
                zone=zone,
                xyz_cm=p[:3].round(3).tolist(),
                rx_rz_rad=p[3:].round(5).tolist(),
                surface="edge"
                if abs(rel[1]) <= depth
                else ("face" if side < 0 else "back"),
                quad_px=quad.round(2).tolist(),
                in_frame=count,
                visible=v,
                occluded_ratio=round(1 - v / count, 4) if count else None,
            )
        )
    return dict(
        frame=frame,
        t_ms=round(1000 * frame / fps, 3),
        eye_cm=np.round(camera, 5).tolist(),
        camera_to_world=T.round(7).tolist(),
        tiles=result,
    )


grid = np.array(
    list(
        product(
            np.linspace(-D * 0.43, D * 0.43, 8), np.linspace(-H * 0.448, H * 0.448, 10)
        )
    )
)
if __name__ == "__main__":
    start = time.time()
    frames = [int(n) for n in os.environ.get("CHECK", "").split(",") if n]
    data = out / "frames.jsonl"
    if frames:
        data = shot.work / "inspect.jsonl"
    with data.with_suffix(".partial").open("w") as fp:
        for frame in frames or range(450):
            row = sample(frame)
            fp.write(json.dumps(row, separators=(",", ":")) + "\n")
            if frame % 15 == 0 or frames:
                print(
                    frame,
                    round(time.time() - start, 2),
                    [
                        (x["code"], x["visible"])
                        for x in row["tiles"]
                        if x["surface"] == "face" and x["visible"]
                    ],
                    flush=True,
                )
    data.with_suffix(".partial").replace(data)
    if not frames:
        spec = dict(
            source="brain/fixtures/regional/cs.json",
            game_id=fixture["id"],
            rule="cs-v1",
            pov=0,
            seats=["东", "南", "西", "北"],
            cast=[0, 1, 2, 3],
            fps=30,
            frames=450,
            size=[1920, 1080],
            lens_mm=21.6,
            sensor_width_mm=36,
            units="cm",
            samples_per_side=len(grid),
            points="8x10 inset grid. in_frame counts samples inside frustum, visible excludes occlusion. Test only, no legibility inference.",
            order="quad_px TL TR BR BL in local face coordinates. Projected coordinates may be out of bounds. ID is zero-based wall index.",
            events=events,
        )
        (out / "events.json").write_text(
            json.dumps(spec, indent=2, ensure_ascii=False) + "\n"
        )
