"""Parse all vivo X Fold6 real-device logs and re-evaluate saved cohort JSONs
under exact measured hardware latency models (pure NN and end-to-end with
measured ARM64 C++ pre/post-processing + CS2 policy overhead).
"""
from __future__ import annotations

import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

ROOT = Path("/Users/mac/images/projects/AI-glass")
REPO = ROOT / "build/antigravity-vision/repo"
OUT = ROOT / "build/antigravity-vision/outputs"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(ROOT))

from brain.vision.android_rt.realtime_eval import estimate_frame_ms, p95


def parse_state(p: Path) -> dict:
    if not p.is_file():
        return {}
    txt = p.read_text(errors="ignore")
    out = {}
    m = re.search(r"temperature:\s*(\d+)", txt)
    if m:
        out["temp_c"] = int(m.group(1)) / 10.0
    m = re.search(r"level:\s*(\d+)", txt)
    if m:
        out["batt_pct"] = int(m.group(1))
    m = re.search(r"mWakefulness=(\w+)", txt)
    if m:
        out["wake"] = m.group(1)
    m = re.search(r"Thermal Status:\s*(\d+)", txt)
    if m:
        out["thermal"] = int(m.group(1))
    freqs = {}
    for cm in re.finditer(r"(cpu\d)=(\d+)", txt):
        freqs[cm.group(1)] = int(cm.group(2)) // 1000  # MHz
    if freqs:
        out["freqs_mhz"] = freqs
    return out


def parse_android_log(log_path: Path) -> dict:
    frames = defaultdict(float)
    by_net = defaultdict(list)
    by_net_frame = defaultdict(lambda: defaultdict(float))
    loads = {}
    order = []
    seen = set()
    for line in log_path.read_text().splitlines():
        if line.startswith("LOAD "):
            _, k, ms = line.split()
            loads[k] = float(ms)
        elif line.startswith("RUN "):
            parts = line.split()
            frame, cid, net, ms = parts[1], parts[2], parts[3], float(parts[4])
            if frame == "warm":
                continue
            if frame not in seen:
                seen.add(frame)
                order.append(frame)
            frames[frame] += ms
            by_net[net].append((cid, ms))
            by_net_frame[net][frame] += ms
    vals = [frames[f] for f in order]
    pre = parse_state(log_path.with_name(log_path.stem + "_pre.state"))
    post = parse_state(log_path.with_name(log_path.stem + "_post.state"))
    return {
        "name": log_path.stem,
        "path": str(log_path),
        "n_frames": len(vals),
        "mean_ms": round(mean(vals), 2) if vals else 0.0,
        "med_ms": round(median(vals), 2) if vals else 0.0,
        "p95_ms": round(p95(vals), 2) if vals else 0.0,
        "max_ms": round(max(vals), 2) if vals else 0.0,
        "min_ms": round(min(vals), 2) if vals else 0.0,
        "le_200": sum(x <= 200.0 for x in vals),
        "load_ms": round(sum(loads.values()), 1),
        "finder_ms": round(sum(by_net_frame["finder_v24"].values()) / len(vals), 2) if vals else 0.0,
        "faces_ms": round(sum(by_net_frame["faces_v24"].values()) / len(vals), 2) if vals else 0.0,
        "action_ms": round(sum(by_net_frame["action_v23"].values()) / len(vals), 2) if vals else 0.0,
        "strip_ms": round(sum(by_net_frame["strip_v23"].values()) / len(vals), 2) if vals else 0.0,
        "frames": {f: round(frames[f], 2) for f in order},
        "order": order,
        "pre": pre,
        "post": post,
    }


def fit_profile_from_log(log_path: Path, manifest_path: Path, non_nn_ms: float) -> dict:
    """Fit linear per-Mpx / per-crop latency model directly from real Android log + manifest."""
    m = json.loads(manifest_path.read_bytes())["samples"]
    fdr_pts, fac_pts, act_ms, str_ms = [], [], [], []
    for line in log_path.read_text().splitlines():
        if not line.startswith("RUN "):
            continue
        parts = line.split()
        frame, cid, net, ms = parts[1], parts[2], parts[3], float(parts[4])
        if frame == "warm" or cid not in m:
            continue
        shape = m[cid]["shape"]
        if net == "finder_v24":
            fdr_pts.append((shape[2] * shape[3] / 1e6, ms))
        elif net == "faces_v24":
            fac_pts.append((shape[0], ms))
        elif net == "action_v23":
            act_ms.append(ms)
        elif net == "strip_v23":
            str_ms.append(ms)

    # Fit finder: separate main (>0.2 Mpx) vs small (160x160 = 0.0256 Mpx)
    big_f = [p for p in fdr_pts if p[0] > 0.2]
    sml_f = [p for p in fdr_pts if p[0] <= 0.2]
    if big_f and sml_f:
        x1, y1 = mean(p[0] for p in sml_f), mean(p[1] for p in sml_f)
        x2, y2 = mean(p[0] for p in big_f), mean(p[1] for p in big_f)
        slope_f = (y2 - y1) / max(1e-6, x2 - x1)
        ovh_f = max(0.0, y2 - slope_f * x2)
    else:
        x2, y2 = mean(p[0] for p in fdr_pts), mean(p[1] for p in fdr_pts)
        ovh_f = 2.0
        slope_f = (y2 - ovh_f) / x2

    # Fit faces: linear regression ms = ovh + slope * batch
    xs = [p[0] for p in fac_pts]
    ys = [p[1] for p in fac_pts]
    mx, my = mean(xs), mean(ys)
    var_x = sum((x - mx) ** 2 for x in xs)
    if var_x > 1e-6:
        slope_c = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / var_x
        ovh_c = max(0.0, my - slope_c * mx)
    else:
        ovh_c = 1.0
        slope_c = (my - ovh_c) / max(1.0, mx)

    return {
        "finder_ms_per_mpx": round(slope_f, 2),
        "finder_overhead_ms": round(ovh_f, 2),
        "faces_ms_per_crop": round(slope_c, 3),
        "faces_overhead_ms": round(ovh_c, 2),
        "action_ms": round(mean(act_ms), 2) if act_ms else 5.0,
        "strip_ms": round(mean(str_ms), 2) if str_ms else 5.0,
        "non_nn_ms": non_nn_ms,
        "pad_faces": False,
    }


def rescore_saved_cohort(json_paths: list[Path], hw_profiles: dict[str, dict]) -> dict:
    """Re-simulate independent 5 Hz wall clock on saved cohort JSONs under exact HW profiles."""
    items = [json.loads(p.read_bytes()) for p in sorted(json_paths)]
    out = {}
    for pname, prof in hw_profiles.items():
        all_fms = []
        max_bk = 0.0
        end_bk = 0.0
        over_200 = 0
        tot_frames = 0
        plays_all, calls_all = [], []
        tot_turns = board_ok = opt_ok = opt_app = call_exact = pos_opps = fp = sp = extra_p = res_f = 0

        for it in items:
            ref = it["profiles"]["xnn4_40f_mean"]
            sc = ref["score"]
            tot_turns += len(sc["turns"])
            board_ok += sum(t["board_exact"] for t in sc["turns"])
            opt_ok += sc["optimal_matches"]
            opt_app += sc["b10_applicable_turns"]
            call_exact += sc["call_exact_hits"]
            pos_opps += sc["positive_opps"]
            fp += sc["call_fp_on_negative"]
            sp += sc["spurious_calls"]
            extra_p += ref["extra_plays"]

            cstats = it["call_stats"]
            durs = [estimate_frame_ms(cs, prof) for cs in cstats]
            n = len(durs)
            tot_frames += n
            all_fms.extend(durs)
            over_200 += sum(d > 200.0 for d in durs)

            # Simulate FIFO wall-clock 5 Hz queue
            fin = [0.0] * n
            qwait = [0.0] * n
            wfree = 0.0
            for i in range(n):
                arr = i * 200.0
                st = max(arr, wfree)
                f_t = st + durs[i]
                wfree = f_t
                fin[i] = f_t
                qwait[i] = st - arr
                bk = f_t - arr
                if bk > max_bk:
                    max_bk = bk
            if n and (fin[-1] - (n - 1) * 200.0) > end_bk:
                end_bk = fin[-1] - (n - 1) * 200.0

            # Recompute real-time margins for every play & call
            for p_row in ref["play_rt"]:
                res_f += int(p_row["residual_frame"])
                tf = p_row["trigger_frame"]
                if tf is not None:
                    disp = fin[tf]
                    margin = p_row["deadline_ms"] - disp
                    qw = qwait[tf]
                    proc = durs[tf]
                else:
                    disp = margin = qw = proc = None
                plays_all.append({
                    "clip": it["clip"],
                    "event": p_row["event"],
                    "optimal": p_row["optimal"],
                    "margin_ms": margin,
                    "evidence_wait_ms": p_row["evidence_wait_ms"],
                    "queue_wait_ms": qw,
                    "proc_ms": proc,
                    "timely": bool(margin is not None and margin > 0),
                    "timely_200": bool(margin is not None and margin > 200.0),
                    "timely_opt": bool(margin is not None and margin > 0 and p_row["optimal"]),
                    "timely_200_opt": bool(margin is not None and margin > 200.0 and p_row["optimal"]),
                })

            for c_row in ref["call_rt"]:
                tf = c_row["trigger_frame"]
                if tf is not None:
                    disp = fin[tf]
                    margin = c_row["deadline_ms"] - disp
                    qw = qwait[tf]
                    proc = durs[tf]
                else:
                    disp = margin = qw = proc = None
                calls_all.append({
                    "clip": it["clip"],
                    "event": c_row["event"],
                    "tile": c_row["tile"],
                    "legal_calls": c_row["legal_calls"],
                    "hit": c_row["hit"],
                    "exact": c_row["exact"],
                    "margin_ms": margin,
                    "evidence_wait_ms": c_row["evidence_wait_ms"],
                    "queue_wait_ms": qw,
                    "proc_ms": proc,
                    "timely": bool(margin is not None and margin > 0),
                    "timely_200": bool(margin is not None and margin > 200.0),
                    "timely_exact": bool(margin is not None and margin > 0 and c_row["exact"]),
                    "timely_200_exact": bool(margin is not None and margin > 200.0 and c_row["exact"]),
                })

        by_type = {}
        for ct in ("CHI", "PENG", "GANG", "HU"):
            sub = [c for c in calls_all if ct in c["legal_calls"]]
            if not sub:
                by_type[ct] = {"opps": 0, "status": "unverified_zero_samples"}
            else:
                ms_list = [c["margin_ms"] for c in sub if c["margin_ms"] is not None]
                ev_list = [c["evidence_wait_ms"] for c in sub if c["evidence_wait_ms"] is not None]
                by_type[ct] = {
                    "opps": len(sub),
                    "hit": sum(c["hit"] for c in sub),
                    "timely_gt0": sum(c["timely"] and c["hit"] for c in sub),
                    "timely_gt200": sum(c["timely_200"] and c["hit"] for c in sub),
                    "evidence_med_ms": round(median(ev_list), 1) if ev_list else None,
                    "margin_med_ms": round(median(ms_list), 1) if ms_list else None,
                    "margin_min_ms": round(min(ms_list), 1) if ms_list else None,
                }

        p_margins = [p["margin_ms"] for p in plays_all if p["margin_ms"] is not None]
        c_margins = [c["margin_ms"] for c in calls_all if c["margin_ms"] is not None]
        c_misses = [
            {k: c[k] for k in ("clip", "event", "tile", "legal_calls", "evidence_wait_ms", "queue_wait_ms", "proc_ms", "margin_ms")}
            for c in calls_all if not c["timely_exact"]
        ]
        out[pname] = {
            "games": len(items),
            "frames": tot_frames,
            "frame_mean_ms": round(mean(all_fms), 1),
            "frame_med_ms": round(median(all_fms), 1),
            "frame_p95_ms": round(p95(all_fms), 1),
            "frame_max_ms": round(max(all_fms), 1),
            "le_200_pct": round(100.0 * (tot_frames - over_200) / tot_frames, 2),
            "backlog_max_ms": round(max_bk, 1),
            "backlog_end_max_ms": round(end_bk, 1),
            "board_exact": f"{board_ok}/{tot_turns}",
            "optimal": f"{opt_ok}/{opt_app}",
            "call_exact": f"{call_exact}/{pos_opps}",
            "fp": fp,
            "spurious": sp,
            "extra_plays": extra_p,
            "residual_frame": res_f,
            "play_timely_gt0": f"{sum(p['timely_opt'] for p in plays_all)}/{len(plays_all)}",
            "play_timely_gt200": f"{sum(p['timely_200_opt'] for p in plays_all)}/{len(plays_all)}",
            "play_margin_med_ms": round(median(p_margins), 1) if p_margins else None,
            "play_margin_min_ms": round(min(p_margins), 1) if p_margins else None,
            "call_timely_gt0": f"{sum(c['timely_exact'] for c in calls_all)}/{len(calls_all)}",
            "call_timely_gt200": f"{sum(c['timely_200_exact'] for c in calls_all)}/{len(calls_all)}",
            "call_margin_med_ms": round(median(c_margins), 1) if c_margins else None,
            "call_margin_min_ms": round(min(c_margins), 1) if c_margins else None,
            "by_call_type": by_type,
            "missed_or_late_calls": c_misses,
        }
    return out


def main():
    # 1. Summarize all Android runs
    key_logs = [
        ("base_xnn4_asleep", OUT / "android_baseline40/b01_xnn4_s0_fp32.log", ROOT / "build/phone-cs2.a4lIzz/vision/manifest.json", 17.7),
        ("base_xnn4_awake6", OUT / "android_xnn_sweep/s01_xnn4_s0_fp32.log", ROOT / "build/phone-cs2.a4lIzz/vision/manifest.json", 17.7),
        ("base_xnn8_asleep", OUT / "android_baseline40/b05_xnn8_s1_fp32.log", ROOT / "build/phone-cs2.a4lIzz/vision/manifest.json", 17.7),
        ("base_int8_4t_asleep", OUT / "android_int8_mlas/m11_cpu4_int8qop_full40.log", ROOT / "build/phone-cs2.a4lIzz/vision/manifest.json", 17.7),
        ("base_int8_8t_asleep", OUT / "android_int8_mlas/m12_cpu8_int8qop_full40.log", ROOT / "build/phone-cs2.a4lIzz/vision/manifest.json", 17.7),
        ("p1_xnn4_asleep", OUT / "android_opt40_P1/p1_xnn4_fp32.log", OUT / "opt40_P1/manifest.json", 17.7),
        ("p1_xnn8_asleep", OUT / "android_opt40_P1/p1_xnn8_fp32.log", OUT / "opt40_P1/manifest.json", 17.7),
        ("p1_int8_4t_asleep", OUT / "android_opt40_P1/p1_cpu4_int8qop.log", OUT / "opt40_P1/manifest.json", 17.7),
        ("p1_int8_6t_asleep", OUT / "android_opt40_P1/p1_cpu6_int8qop.log", OUT / "opt40_P1/manifest.json", 17.7),
        ("p1_int8_8t_asleep", OUT / "android_opt40_P1/p1_cpu8_int8qop.log", OUT / "opt40_P1/manifest.json", 17.7),
        ("p3_xnn4_asleep", OUT / "android_opt40_P3_extra/p3_xnn4_fp32.log", OUT / "opt40_P3/manifest.json", 11.6),
        ("p3_xnn8_asleep", OUT / "android_opt40_P3_extra/p3_xnn8_fp32.log", OUT / "opt40_P3/manifest.json", 11.6),
        ("p3_int8_small4_asleep", OUT / "android_opt40_P3_extra/p3_small4_int8qop.log", OUT / "opt40_P3/manifest.json", 11.6),
        ("p3_int8_4t_asleep", OUT / "android_opt40_P3/p3_cpu4_int8qop.log", OUT / "opt40_P3/manifest.json", 11.6),
        ("p3_int8_6t_asleep", OUT / "android_opt40_P3/p3_cpu6_int8qop.log", OUT / "opt40_P3/manifest.json", 11.6),
        ("p3_int8_8t_asleep", OUT / "android_opt40_P3/p3_cpu8_int8qop.log", OUT / "opt40_P3/manifest.json", 11.6),
        ("p3_int8_8t_spin0", OUT / "android_spin_check/p3_cpu8_spin0.log", OUT / "opt40_P3/manifest.json", 11.6),
        ("p6_xnn4_asleep", OUT / "android_opt40_P6/p6_xnn4_fp32.log", OUT / "opt40_P6/manifest.json", 14.5),
        ("p6_xnn8_asleep", OUT / "android_opt40_P6/p6_xnn8_fp32.log", OUT / "opt40_P6/manifest.json", 14.5),
        ("p6_int8_small4_asleep", OUT / "android_opt40_P6/p6_small4_int8qop.log", OUT / "opt40_P6/manifest.json", 14.5),
        ("p6_int8_4t_asleep", OUT / "android_opt40_P6/p6_cpu4_int8qop.log", OUT / "opt40_P6/manifest.json", 14.5),
        ("p6_int8_6t_asleep", OUT / "android_opt40_P6/p6_cpu6_int8qop.log", OUT / "opt40_P6/manifest.json", 14.5),
        ("p6_int8_8t_asleep", OUT / "android_opt40_P6/p6_cpu8_int8qop.log", OUT / "opt40_P6/manifest.json", 14.5),
        ("p6_int8_6t_paced200", OUT / "android_opt40_P6/p6_cpu6_paced200.log", OUT / "opt40_P6/manifest.json", 14.5),
        ("p6_int8_8t_paced200", OUT / "android_opt40_P6/p6_cpu8_paced200.log", OUT / "opt40_P6/manifest.json", 14.5),
    ]

    android_summary = {}
    fitted_profiles = {}
    print("=== VIVO X FOLD6 MEASURED 40-FRAME BENCHMARKS ===")
    for label, lp, mp, non_nn in key_logs:
        if not lp.is_file():
            continue
        st = parse_android_log(lp)
        prof = fit_profile_from_log(lp, mp, non_nn)
        android_summary[label] = st
        fitted_profiles[label] = prof
        # Also create pure-NN version
        fitted_profiles[label + "_nn_only"] = dict(prof, non_nn_ms=0.0)
        m234 = st["frames"].get("motion-234")
        t133 = st["frames"].get("table-133")
        m247 = st["frames"].get("motion-247")
        print(
            f"{label:22s} | n={st['n_frames']:2d} mean={st['mean_ms']:6.1f} med={st['med_ms']:6.1f} "
            f"p95={st['p95_ms']:6.1f} max={st['max_ms']:6.1f} <=200={st['le_200']:2d}/{st['n_frames']:2d} "
            f"| m234={str(m234):>6s} t133={str(t133):>6s} m247={str(m247):>6s} "
            f"| wake={st['pre'].get('wake','?')} T={st['pre'].get('temp_c','?')}->{st['post'].get('temp_c','?')}"
        )

    # Check sustained runs if present
    sust_dir = OUT / "android_sustained"
    sust_summary = {}
    if sust_dir.is_dir():
        print("\n=== VIVO X FOLD6 SUSTAINED & A/B/A CONTROL RUNS ===")
        for lp in sorted(sust_dir.glob("*.log")):
            st = parse_android_log(lp)
            sust_summary[lp.stem] = st
            print(
                f"{lp.stem:28s} | n={st['n_frames']:3d} mean={st['mean_ms']:6.1f} med={st['med_ms']:6.1f} "
                f"p95={st['p95_ms']:6.1f} max={st['max_ms']:6.1f} <=200={st['le_200']:3d}/{st['n_frames']:3d} "
                f"| wake={st['pre'].get('wake','?')}->{st['post'].get('wake','?')} "
                f"T={st['pre'].get('temp_c','?')}->{st['post'].get('temp_c','?')} "
                f"th={st['pre'].get('thermal','?')}->{st['post'].get('thermal','?')}"
            )

    (OUT / "android_measured_summary.json").write_text(
        json.dumps({"benchmarks": android_summary, "sustained": sust_summary, "fitted_profiles": fitted_profiles}, indent=2)
    )
    print("\nSaved build/antigravity-vision/outputs/android_measured_summary.json")


if __name__ == "__main__":
    main()
