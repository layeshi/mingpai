"""Re-render selected frames with per-pixel tile IDs and lens distance in a multilayer EXR."""

import sys
import os
from pathlib import Path
import argparse
import json
import shutil

sys.path.insert(0, str(Path(__file__).resolve().parent))
parser = argparse.ArgumentParser()
parser.add_argument("job", type=Path)
parser.add_argument(
    "--frames", default="0", help="Comma-separated zero-based frame IDs or all"
)
args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])
job = args.job.resolve()
os.environ.update(
    MINGJU_SHOT=str(job / "plan.json"), TAKE="layers", SAMPLES="1", SIZE="100"
)
import scene as shot

settings = json.loads((job / "settings.json").read_text())
s = shot.s
s.render.resolution_x, s.render.resolution_y, fps = settings["format"]
s.render.image_settings.media_type = "MULTI_LAYER_IMAGE"
s.render.image_settings.file_format = "OPEN_EXR_MULTILAYER"
s.render.image_settings.color_depth = "32"
s.render.image_settings.exr_codec = "ZIP"
s.cycles.use_denoising = False
s.view_layers[0].use_pass_object_index = True
s.view_layers[0].use_pass_z = True
for uid, parts in shot.tiles.items():
    for mesh in parts:
        mesh.pass_index = uid + 1
out = job / "layers"
out.mkdir(exist_ok=True)
frames = (
    range(settings["frames"])
    if args.frames == "all"
    else list(map(int, args.frames.split(",")))
)
for n in frames:
    if n < 0 or n >= settings["frames"]:
        raise ValueError("帧号超界")
    file = out / f"{n:06d}.exr"
    if file.exists():
        continue
    if shutil.disk_usage(job).free < 16 * 1024**3:
        raise RuntimeError("保留磁盘空间不足")
    shot.animate(settings["start"] + n / fps)
    s.render.filepath = str(out / "partial.exr")
    shot.b.ops.render.render(write_still=True)
    (out / "partial.exr").replace(file)
