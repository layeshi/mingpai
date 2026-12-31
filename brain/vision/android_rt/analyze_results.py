"""Generate full before/after comparison tables, 3-keyframe audits, and failure logs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean, median

from brain.vision.android_rt.realtime_eval import aggregate_realtime


def inspect_key_frames(ablation_dir: Path, presets: list[str], profile: str = "xnn4_40f_mean"):
    print(f"\n=== 3 Key Trigger Frames Audit ({profile}) ===")
    targets = [
        ("d8910610ff0e409d", "call", 27, "motion f234 可碰B9"),
        ("48a90a8627a544e7", "play", 19, "table f133 打W9"),
        ("d8910610ff0e409d", "play", 29, "motion f247 碰后打T8"),
    ]
    for p in presets:
        print(f"\n-- Preset: {p} --")
        for clip, kind, ev_id, label in targets:
            path = ablation_dir / f"{p}__{clip}.json"
            if not path.is_file():
                continue
            data = json.loads(path.read_bytes())
            ev_list = data["profiles"][profile]["call_rt" if kind == "call" else "play_rt"]
            row = next((r for r in ev_list if r["event"] == ev_id), None)
            if not row:
                print(f"  {label}: MISSING")
                continue
            f = row["trigger_frame"]
            cs = data["call_stats"][f] if f is not None else None
            print(
                f"  {label:22s}: trig=f{f} mode={cs['mode'] if cs else '-'} "
                f"ev_wait={row['evidence_wait_ms']}ms "
                f"done={row['complete_ms']}ms deadline={row['deadline_ms']}ms "
                f"margin={row['margin_ms']}ms "
                f"ok={row.get('optimal', row.get('exact'))} timely={row['timely']} "
                f"fdr={cs['finder_shapes'] if cs else '-'} fc={cs['faces_batches'] if cs else '-'}"
            )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path)
    ap.add_argument("--profile", default="xnn4_40f_mean")
    args = ap.parse_args()
    summary = json.loads((args.dir / "summary.json").read_bytes())
    presets = list(summary.keys())
    inspect_key_frames(args.dir, presets, args.profile)


if __name__ == "__main__":
    main()
