"""Aggregate all hardware benchmarks, sustained thermal logs, and cohort validations
(demo4, C5 regression 10 games, DEV_CS 36 games — strictly separate!) into
reproducible JSON + Markdown tables for the final engineering report.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

ROOT = Path("/Users/mac/images/projects/AI-glass")
REPO = ROOT / "build/antigravity-vision/repo"
OUT = ROOT / "build/antigravity-vision/outputs"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(ROOT))

from brain.vision.android_rt.build_evidence_tables import (
    fit_profile_from_log,
    parse_android_log,
    rescore_saved_cohort,
)
from brain.vision.android_rt.realtime_eval import p95


def analyze_sustained_loops(log_path: Path) -> list[dict]:
    """Group repeated frames (`frame#r0`..`frame#r9`) by loop index to audit thermal drift."""
    by_rep = defaultdict(lambda: defaultdict(float))
    for line in log_path.read_text().splitlines():
        if not line.startswith("RUN "):
            continue
        parts = line.split()
        ftag, ms = parts[1], float(parts[4])
        if ftag == "warm":
            continue
        if "#r" in ftag:
            base, rstr = ftag.rsplit("#r", 1)
            rep = int(rstr)
        else:
            base, rep = ftag, 0
        by_rep[rep][base] += ms
    out = []
    for rep in sorted(by_rep):
        vals = list(by_rep[rep].values())
        out.append({
            "loop": rep,
            "frames": len(vals),
            "mean_ms": round(mean(vals), 1),
            "med_ms": round(median(vals), 1),
            "p95_ms": round(p95(vals), 1),
            "max_ms": round(max(vals), 1),
            "le_200": sum(v <= 200.0 for v in vals),
        })
    return out


def summarize_cohort_dir(cohort_dir: Path, prefix: str, hw_profiles: dict[str, dict]) -> dict | None:
    if not cohort_dir.is_dir():
        return None
    paths = sorted(cohort_dir.glob(f"{prefix}__*.json"))
    if not paths:
        return None
    return rescore_saved_cohort(paths, hw_profiles)


def main():
    summary_path = OUT / "android_measured_summary.json"
    data = json.loads(summary_path.read_bytes())
    profiles = data["fitted_profiles"]

    # Add Codex mixed 40f reference profile (from 4-pad.log: 890ms NN + 17.7ms non-NN)
    profiles["codex_40f_mixed"] = {
        "finder_ms_per_mpx": 990.0,
        "finder_overhead_ms": 4.0,
        "faces_ms_per_crop": 4.15,
        "faces_overhead_ms": 4.0,
        "action_ms": 5.2,
        "strip_ms": 5.2,
        "non_nn_ms": 17.7,
        "pad_faces": True,
    }

    report = {"sustained_loops": {}, "cohorts": {}}

    # 1. Sustained loop drift analysis
    sust_dir = OUT / "android_sustained"
    if sust_dir.is_dir():
        for name in ("s02_p3_cpu6_int8_paced400", "s03_p3_cpu6_int8_burst200", "s04_p1_cpu8_int8_paced200"):
            lp = sust_dir / f"{name}.log"
            if lp.is_file():
                loops = analyze_sustained_loops(lp)
                report["sustained_loops"][name] = loops
                print(f"\n=== LOOP DRIFT: {name} ===")
                for l in loops:
                    print(
                        f"  loop {l['loop']:2d}: n={l['frames']:2d} mean={l['mean_ms']:5.1f} "
                        f"med={l['med_ms']:5.1f} p95={l['p95_ms']:5.1f} max={l['max_ms']:5.1f} <=200={l['le_200']}/{l['frames']}"
                    )

    # 2. Evaluate all available cohorts strictly separately
    eval_specs = [
        ("demo4_fp32_baseline", OUT / "ablation_demo4", "baseline", ["base_xnn4_asleep", "codex_40f_mixed", "base_xnn4_awake6", "base_int8_4t_asleep", "base_int8_8t_asleep"]),
        ("demo4_fp32_P1", OUT / "ablation_demo4", "P1_w1024_rot1", ["p1_xnn4_asleep", "p1_int8_6t_asleep", "p1_int8_8t_asleep"]),
        ("demo4_fp32_P2", OUT / "ablation_demo4", "P2_w1024_rot1_bgr", ["p1_int8_6t_asleep", "p1_int8_8t_asleep"]),
        ("demo4_fp32_P3", OUT / "ablation_demo4", "P3_w768_rot1", ["p3_xnn4_asleep", "p3_int8_small4_asleep", "p3_int8_4t_asleep", "p3_int8_6t_asleep", "p3_int8_8t_asleep"]),
        ("demo4_fp32_P4", OUT / "ablation_demo4", "P4_w768_rot1_bgr", ["p3_int8_6t_asleep"]),
        ("demo4_fp32_P5", OUT / "ablation_demo4", "P5_w768_skip1_rot1", ["p3_int8_6t_asleep"]),
        ("demo4_int8qop_P1", OUT / "ablation_int8qop_demo4", "P1_w1024_rot1", ["p1_int8_6t_asleep", "p1_int8_8t_asleep", "p1_int8_8t_asleep_nn_only"]),
        ("demo4_int8qop_P6", OUT / "ablation_int8qop_demo4", "P6_w896_rot1", ["p6_int8_small4_asleep", "p6_int8_4t_asleep", "p6_int8_6t_asleep", "p6_int8_8t_asleep", "p6_int8_8t_asleep_nn_only"]),
        ("demo4_int8qop_P3", OUT / "ablation_int8qop_demo4", "P3_w768_rot1", ["p3_int8_small4_asleep", "p3_int8_4t_asleep", "p3_int8_6t_asleep", "p3_int8_8t_asleep", "p3_int8_6t_asleep_nn_only"]),
        ("reg10_fp32_baseline", OUT / "validation_fp32_reg10", "baseline", ["base_xnn4_asleep", "codex_40f_mixed", "base_xnn4_awake6", "base_int8_8t_asleep"]),
        ("reg10_int8qop_P1", OUT / "validation_int8qop_reg10", "P1_w1024_rot1", ["p1_int8_6t_asleep", "p1_int8_8t_asleep", "p1_int8_8t_asleep_nn_only"]),
        ("reg10_int8qop_P6", OUT / "validation_int8qop_reg10", "P6_w896_rot1", ["p6_int8_small4_asleep", "p6_int8_4t_asleep", "p6_int8_6t_asleep", "p6_int8_8t_asleep", "p6_int8_8t_asleep_nn_only"]),
        ("reg10_int8qop_P3", OUT / "validation_int8qop_reg10", "P3_w768_rot1", ["p3_int8_small4_asleep", "p3_int8_4t_asleep", "p3_int8_6t_asleep", "p3_int8_8t_asleep"]),
        ("dev36_fp32_baseline", OUT / "validation_fp32_dev36", "baseline", ["base_xnn4_asleep", "codex_40f_mixed", "base_xnn4_awake6", "base_int8_8t_asleep"]),
        ("dev36_int8qop_P1", OUT / "validation_int8qop_dev36", "P1_w1024_rot1", ["p1_int8_6t_asleep", "p1_int8_8t_asleep", "p1_int8_8t_asleep_nn_only"]),
        ("dev36_int8qop_P6", OUT / "validation_int8qop_dev36", "P6_w896_rot1", ["p6_int8_small4_asleep", "p6_int8_4t_asleep", "p6_int8_6t_asleep", "p6_int8_8t_asleep", "p6_int8_8t_asleep_nn_only"]),
        ("dev36_int8qop_P3", OUT / "validation_int8qop_dev36", "P3_w768_rot1", ["p3_int8_small4_asleep", "p3_int8_4t_asleep", "p3_int8_6t_asleep", "p3_int8_8t_asleep"]),
    ]

    for label, cdir, pref, pnames in eval_specs:
        sub_profs = {k: profiles[k] for k in pnames if k in profiles}
        res = summarize_cohort_dir(cdir, pref, sub_profs)
        if not res:
            continue
        report["cohorts"][label] = res
        print(f"\n=== COHORT: {label} ===")
        for pn, r in res.items():
            ct = r["by_call_type"]
            ct_str = " ".join(
                f"{k}:{ct[k]['timely_gt0']}/{ct[k]['opps']}(>200:{ct[k]['timely_gt200']})"
                if ct[k]["opps"] > 0 else f"{k}:0/0(unverified)"
                for k in ("CHI", "PENG", "GANG", "HU")
            )
            print(
                f"  {pn:24s} | g={r['games']:2d} f_mean={r['frame_mean_ms']:5.1f} p95={r['frame_p95_ms']:5.1f} "
                f"<=200={r['le_200_pct']:5.1f}% bk_max={r['backlog_max_ms']:8.1f} | "
                f"brd={r['board_exact']} opt={r['optimal']} call={r['call_exact']} fp={r['fp']} sp={r['spurious']} "
                f"| play>0={r['play_timely_gt0']} (>200={r['play_timely_gt200']}) "
                f"call>0={r['call_timely_gt0']} (>200={r['call_timely_gt200']}) | {ct_str}"
            )

    (OUT / "full_evidence_tables.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print("\nSaved build/antigravity-vision/outputs/full_evidence_tables.json")


if __name__ == "__main__":
    main()
