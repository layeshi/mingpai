"""One Blender process for a resumable chunk. Each label and image share a pose."""

import sys, os, json, shutil
from pathlib import Path

sys.path.insert(0, str(Path("brain/virtual").resolve()))
import labels
from scene import s, b, performance, animate

job = Path(os.environ["MINGJU_SHOT"]).parent
settings = json.loads((job / "settings.json").read_text())
first, last = map(int, sys.argv[sys.argv.index("--") + 1 :])
width, height, fps = settings["format"]
s.render.resolution_x = labels.W = width
s.render.resolution_y = labels.Hpx = height
s.render.resolution_percentage = 100
s.render.fps = fps
for f in range(first, last):
    if (job / "pause").exists() or shutil.disk_usage(job).free < 16 * 1024**3:
        (job / "pause").touch()
        break
    file = job / f"{f:06d}.jpg"
    if file.exists() and file.with_suffix(".json").exists():
        continue
    t = settings["start"] + f / fps
    row = labels.sample(f, fps, settings["start"])
    row["game_time"] = round(t, 6)
    s.render.filepath = str(job / "next.jpg")
    b.ops.render.render(write_still=True)
    file.with_suffix(".json").write_text(json.dumps(row, separators=(",", ":")))
    (job / "next.jpg").replace(file)
    print("RENDERED", f, flush=True)
