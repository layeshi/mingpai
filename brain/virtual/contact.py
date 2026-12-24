"""Measure possible contact defects. Console diagnostics, never input to the observer."""

import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path("brain/virtual").resolve()))
os.environ.update(FRAMES="0", TAKE="contact", SAMPLES="1", SIZE="20")
import scene as shot
from motion import *


def points(o, dg):
    geo = o.evaluated_get(dg).data
    v = np.empty(3 * len(geo.vertices), "f")
    geo.vertices.foreach_get("co", v)
    return v.reshape(-1, 3)


def sdf(pt, p):
    R = rot(p[4]) @ rx(p[3])
    # Rounded box approximation. Negative is inside.
    d = np.abs((pt - p[:3]) @ R) - np.array([D, B, H]) * 0.5 + 0.15
    return (
        np.linalg.norm(np.maximum(d, 0.0), axis=1)
        + np.minimum(np.max(d, axis=1), 0.0)
        - 0.15
    )


def measure():
    actors = [o for o in shot.s.objects if o.name.startswith("skin")]
    assert len(actors) == 4
    deps = shot.b.context.evaluated_depsgraph_get()
    rows = []
    for i in range(450):
        t = i / 30
        shot.animate(t)
        skin = [points(o, deps) for o in actors]
        active = []
        for seat, side, tid, start, end in takes:
            if not start <= t <= end:
                continue
            for k in pair if tid == pair[0] else [tid]:
                dist = sdf(skin[seat], state(k, t)[2])
                active.append(
                    dict(
                        id=k,
                        seat=seat,
                        min_mm=round(10 * float(dist.min()), 2),
                        samples_inside_2mm=int((dist < -0.2).sum()),
                    )
                )
        rows.append(dict(frame=i, grasp=active))
        if i % 30 == 0:
            print(i, active, flush=True)
    (shot.work / "contacts.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    measure()
