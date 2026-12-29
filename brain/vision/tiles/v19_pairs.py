"""Check that camera comparisons use identical actions and one held-out wall."""

import argparse
import json
from pathlib import Path

from assessment import read, saved
from blind import digest
from dataset import split, wall_id


def check(folder):
    clips = []
    for group in ("shots", "controls", "mid"):
        for path in sorted((folder / group).glob("*/plan.json")):
            job = path.parent
            plan = read(path)
            config = plan["config"]
            name = config.get("v19_condition", config.get("v19_profile", "reference"))
            clips.append((group, name, job, plan))
    assert len({(g, k) for g, k, job, p in clips}) == len(clips) == 15
    references = {g: (job, p) for g, k, job, p in clips if k == "reference"}
    assert set(references) == {"shots", "mid"}
    common = references["shots"][1]
    wall = wall_id(common["record"]["wall"])
    assert split(wall) == "validation"
    output = []
    for g, k, job, p in clips:
        ref, base = references["mid" if g == "mid" else "shots"]
        assert p["record"] == common["record"] and p["events"] == common["events"]
        expected = read(ref / "settings.json")
        assert read(job / "settings.json") == expected
        assert expected["format"] == [1024, 576, 30]
        assert read(job / "status.json")["state"] == "done"
        camera = quads = 0
        with (ref / "frames.jsonl").open() as a, (job / "frames.jsonl").open() as b:
            for i, (line, other) in enumerate(zip(a, b, strict=True)):
                x, y = json.loads(line), json.loads(other)
                assert x["frame"] == y["frame"] == i and x["t_ms"] == y["t_ms"]
                camera += (
                    x["camera_to_world"] != y["camera_to_world"]
                    or x["eye_cm"] != y["eye_cm"]
                )
                quads += any(
                    u["quad_px"] != v["quad_px"]
                    for u, v in zip(x["tiles"], y["tiles"], strict=True)
                )
        if k in ("reference", "ink_only", "ivory_only", "glare_only", "hold_only"):
            assert camera == quads == 0
        if k == "wide_only":
            assert not camera and quads > 0
        if k in ("reading_only", "turn_only"):
            assert camera > 0 and quads > 0
        if k == "hold_only":
            assert p["holds"] != base["holds"]
        elif k != "occlusion":
            assert p["holds"] == base["holds"]
        output.append(
            {
                "group": g,
                "profile": k,
                "clip": job.name,
                "sha256": digest(job / "video.mp4"),
                "start": expected["start"],
                "frames": expected["frames"],
                "changed_camera_frames": camera,
                "changed_projection_frames": quads,
            }
        )
    return {"wall": wall, "walls": 1, "actions_identical": True, "clips": output}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    saved(args.out, check(args.folder))
