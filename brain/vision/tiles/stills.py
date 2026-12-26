"""Blender worker for sparse paired observations. No video or intermediate frame files."""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path("brain/virtual").resolve()))
import labels
from scene import b, s

job = json.loads(Path(os.environ["MINGJU_SHOT"]).read_text())
s.render.resolution_x = labels.W = job["size"][0]
s.render.resolution_y = labels.Hpx = job["size"][1]
s.render.resolution_percentage = 100
s.render.image_settings.quality = 95
pipe = Path(os.environ["MINGJU_STILL_PIPE"])
for i, t in enumerate(job["times"]):
    if not pipe.is_fifo():
        raise ValueError("expected an in-memory pipe")
    row = labels.sample(0, 30, t)
    b.ops.render.render(write_still=False)
    # Prefix the JPEG with the matching annotation on stdout. Parent drains the FIFO.
    print(
        "OBSERVATION " + json.dumps([i, t, row["tiles"]], separators=(",", ":")),
        flush=True,
    )
    b.data.images["Render Result"].save_render(str(pipe), scene=s)
