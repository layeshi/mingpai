"""Reproject coloured backs for an existing ocean render without changing the movie or face annotations."""

import json
import os
import shutil
import sys
from collections import Counter
from pathlib import Path

job, out = (Path(v).resolve() for v in sys.argv[sys.argv.index("--") + 1 :])
os.environ.update(MINGJU_SHOT=str(job / "plan.json"), SIZE="100", SAMPLES="5")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import labels
from scene import ocean, s

if not ocean:
    raise ValueError("只需更正旧版蓝背牌具标注")
spec = json.loads((job / "settings.json").read_text())
s.render.resolution_x = labels.W = spec["format"][0]
s.render.resolution_y = labels.Hpx = spec["format"][1]
fps = s.render.fps = spec["format"][2]
s.render.resolution_percentage = 100
out.mkdir(parents=True)
for name in (
    "video.mp4",
    "plan.json",
    "settings.json",
    "record.json",
    "events.json",
    "status.json",
):
    shutil.copyfile(job / name, out / name)
counts = Counter()
with (job / "frames.jsonl").open() as src, (out / "frames.tmp").open("x") as dest:
    for f, line in enumerate(src):
        old = json.loads(line)
        new = labels.sample(f, fps, spec["start"])
        for k in ("frame", "eye_cm", "camera_to_world", "t_ms"):
            if old[k] != new[k]:
                raise ValueError(f"机位或帧号不符 {f} {k}")
        for i, (a, b) in enumerate(zip(old["tiles"], new["tiles"], strict=True)):
            if any(
                a[k] != b[k]
                for k in ("id", "zone", "seat", "code", "xyz_cm", "rx_rz_rad")
            ):
                raise ValueError(f"实体不符 {f} {i}")
            if a["surface"] == "back":
                counts["backs"] += 1
                counts["visible_before"] += int(a["visible"] > 0)
                counts["visible_after"] += int(b["visible"] > 0)
                old["tiles"][i] = b
            else:
                counts["unchanged"] += 1
                if a["surface"] == "face" and a != b:
                    raise ValueError(f"正面标注不符 {f} {i}")
        print(json.dumps(old, separators=(",", ":")), file=dest)
        counts["frames"] += 1
        if f % 100 == 0:
            print(f, dict(counts), flush=True)
if counts["frames"] != spec["frames"] or not counts["visible_after"]:
    raise ValueError("标注不完整")
(out / "frames.tmp").replace(out / "frames.jsonl")
(out / "back-check.json").write_text(json.dumps(counts, indent=2) + "\n")
print(dict(counts))
