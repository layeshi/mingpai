"""Blender worker. Rebuild occlusion labels, no rendering or detector calls."""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path("brain/virtual").resolve()))
import labels
from scene import s

path = Path(os.environ["MINGJU_SHOT"])
plan = json.loads(path.read_text())
s.render.resolution_x = labels.W = plan["size"][0]
s.render.resolution_y = labels.Hpx = plan["size"][1]
s.render.resolution_percentage = 100
rows = [labels.sample(0, 30, t)["tiles"] for t in plan["times"]]
(path.parent / "labels.json").write_text(json.dumps(rows))
