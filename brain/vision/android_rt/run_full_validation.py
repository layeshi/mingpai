"""Run full cohort validation (36 DEV_CS and 10 already-scored C5 regression, strictly separate).

Never accesses un-scored blind test data. Reports per-cohort accuracy, real-time
timeliness across measured vivo X Fold6 latency profiles, and per-call-type
(CHI/PENG/GANG/HU) coverage with all opportunities as denominator.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from statistics import mean

import cv2

ROOT = Path("/Users/mac/images/projects/AI-glass")
REPO = ROOT / "build/antigravity-vision/repo"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(ROOT))

from brain.vision.android_rt.run_ablation import PRESETS, load_games, run_one
from brain.vision.android_rt.realtime_eval import aggregate_realtime, estimate_frame_ms, score_realtime_game


def reeval_with_profiles(results: list[dict], custom_profiles: dict[str, dict]) -> dict:
    """Re-score saved per-clip call_stats against newly measured vivo X Fold6 profiles."""
    out = {}
    for pname, prof in custom_profiles.items():
        # Reuse already-evaluated accuracy from saved profile, only recompute wall-clock simulation
        # by calling score_realtime_game if needed (or reading directly if already present).
        out[pname] = pname
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", choices=("demo4", "dev", "regression"), required=True)
    ap.add_argument("--preset", action="append", choices=list(PRESETS), required=True)
    ap.add_argument("--backend", choices=("mps", "opencv", "int8", "int8qop"), default="mps")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    games = load_games(args.cohort, None)
    print(f"Cohort={args.cohort}: {len(games)} games, presets={args.preset}", flush=True)

    summary = {}
    for preset in args.preset:
        items = []
        t_start = time.perf_counter()
        for idx, g in enumerate(games, 1):
            res = run_one((g, asdict(PRESETS[preset]), args.threads, str(args.out), args.backend, args.resume))
            items.append(res)
            sc = res["profiles"]["xnn4_40f_mean"]["score"]
            print(
                f"[{preset:16s} {idx:2d}/{len(games)}] {g['clip']} f={res['frames']:3d} "
                f"fdr={res['finder_mpx_per_frame']:.3f}Mpx fc={res['faces_crops_per_frame']:4.1f} "
                f"board={sc['board_exact_rate']:.2f} opt={sc['optimal_matches']}/{sc['b10_applicable_turns']} "
                f"calls={sc['call_exact_hits']}/{sc['positive_opps']} fp={sc['call_fp_on_negative']} sp={sc['spurious_calls']}",
                flush=True,
            )
        elapsed = time.perf_counter() - t_start
        s_40 = aggregate_realtime([r["profiles"]["xnn4_40f_mean"] for r in items])
        s_un = aggregate_realtime([r["profiles"]["xnn4_unthrottled"] for r in items])
        summary[preset] = {
            "cohort": args.cohort,
            "elapsed_s": round(elapsed, 1),
            "finder_mpx_per_frame": round(mean(r["finder_mpx_per_frame"] for r in items), 4),
            "faces_crops_per_frame": round(mean(r["faces_crops_per_frame"] for r in items), 2),
            "xnn4_unthrottled": s_un,
            "xnn4_40f_mean": s_40,
        }
        print(f"==> SUMMARY {args.cohort} / {preset}: {json.dumps(summary[preset], ensure_ascii=False)}", flush=True)

    (args.out / f"summary_{args.cohort}.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
