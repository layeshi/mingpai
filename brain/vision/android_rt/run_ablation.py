"""Run controlled one-factor-at-a-time ablations on unlocked dev or scored regression sets."""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from statistics import mean

import cv2

ROOT = Path("/Users/mac/images/projects/AI-glass")
REPO = ROOT / "build/antigravity-vision/repo"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(ROOT))

from brain.vision.companion import manifest
from brain.vision.companion.engine import CompanionEngine
from brain.vision.companion_viewer import regression, source
from brain.vision.android_rt.optimized_vision import OptConfig, run_optimized_stream
from brain.vision.android_rt.realtime_eval import (
    ANDROID_PROFILES,
    aggregate_realtime,
    estimate_frame_ms,
    score_realtime_game,
)

PRESETS = {
    "baseline": OptConfig(name="baseline"),
    "A_rot1": OptConfig(name="A_rot1", adaptive_rot=True, rot_thresh=0.98),
    "B_rot1_cache": OptConfig(name="B_rot1_cache", adaptive_rot=True, rot_thresh=0.98, face_cache=True),
    "C_w768": OptConfig(name="C_w768", finder_width=768),
    "C_w832": OptConfig(name="C_w832", finder_width=832),
    "D_roi1024_k5": OptConfig(name="D_roi1024_k5", roi_mode=True, full_interval=5),
    "E_roi1024_k5_rc": OptConfig(
        name="E_roi1024_k5_rc", roi_mode=True, full_interval=5, adaptive_rot=True, rot_thresh=0.98, face_cache=True
    ),
    "F_roi768_k5_rc": OptConfig(
        name="F_roi768_k5_rc",
        finder_width=768,
        roi_mode=True,
        full_interval=5,
        adaptive_rot=True,
        rot_thresh=0.98,
        face_cache=True,
    ),
    "G_roi768_k8_rc": OptConfig(
        name="G_roi768_k8_rc",
        finder_width=768,
        roi_mode=True,
        full_interval=8,
        pan_thresh_640=28.0,
        adaptive_rot=True,
        rot_thresh=0.98,
        face_cache=True,
    ),
    "H_roi832_k6_rc": OptConfig(
        name="H_roi832_k6_rc",
        finder_width=832,
        roi_mode=True,
        full_interval=6,
        pan_thresh_640=25.0,
        adaptive_rot=True,
        rot_thresh=0.98,
        face_cache=True,
    ),
    "I_w768_rc": OptConfig(
        name="I_w768_rc",
        finder_width=768,
        adaptive_rot=True,
        rot_thresh=0.98,
        face_cache=True,
    ),
    "J_w640_rc": OptConfig(
        name="J_w640_rc",
        finder_width=640,
        adaptive_rot=True,
        rot_thresh=0.98,
        face_cache=True,
    ),
    "K_w768_skip1_rc": OptConfig(
        name="K_w768_skip1_rc",
        finder_width=768,
        adaptive_skip=True,
        skip_max_gap=1,
        adaptive_rot=True,
        rot_thresh=0.98,
        face_cache=True,
    ),
    "L_w1024_skip1_rc": OptConfig(
        name="L_w1024_skip1_rc",
        finder_width=1024,
        adaptive_skip=True,
        skip_max_gap=1,
        adaptive_rot=True,
        rot_thresh=0.98,
        face_cache=True,
    ),
    "P1_w1024_rot1": OptConfig(
        name="P1_w1024_rot1",
        finder_width=1024,
        adaptive_rot=True,
        rot_thresh=0.992,
        face_cache=False,
    ),
    "P2_w1024_rot1_bgr": OptConfig(
        name="P2_w1024_rot1_bgr",
        finder_width=1024,
        adaptive_rot=True,
        rot_thresh=0.992,
        face_cache=True,
    ),
    "P3_w768_rot1": OptConfig(
        name="P3_w768_rot1",
        finder_width=768,
        adaptive_rot=True,
        rot_thresh=0.992,
        face_cache=False,
    ),
    "P4_w768_rot1_bgr": OptConfig(
        name="P4_w768_rot1_bgr",
        finder_width=768,
        adaptive_rot=True,
        rot_thresh=0.992,
        face_cache=True,
    ),
    "P5_w768_skip1_rot1": OptConfig(
        name="P5_w768_skip1_rot1",
        finder_width=768,
        adaptive_skip=True,
        skip_max_gap=1,
        adaptive_rot=True,
        rot_thresh=0.992,
        face_cache=False,
    ),
    "P6_w896_rot1": OptConfig(
        name="P6_w896_rot1",
        finder_width=896,
        adaptive_rot=True,
        rot_thresh=0.992,
        face_cache=False,
    ),
}


_MPS_CACHE: dict[str, object] = {}


def _get_mps(path: str):
    if path not in _MPS_CACHE:
        from brain.vision.android_rt.mps_runner import OnnxMpsNet
        _MPS_CACHE[path] = OnnxMpsNet(path, device="mps")
    return _MPS_CACHE[path]


def run_one(task):
    game, cfg_dict, threads, out_dir, backend, resume = task
    out_path = Path(out_dir) / f"{cfg_dict['name']}__{game['clip']}.json" if out_dir else None
    if resume and out_path and out_path.is_file():
        return json.loads(out_path.read_bytes())
    cv2.setNumThreads(threads)
    # Fix tuple deserialization for roi_buckets
    if "roi_buckets" in cfg_dict and isinstance(cfg_dict["roi_buckets"], list):
        cfg_dict["roi_buckets"] = tuple(tuple(x) for x in cfg_dict["roi_buckets"])
    cfg = OptConfig(**cfg_dict)
    engine = CompanionEngine()
    weights = ROOT / "build/companion/weights"
    video_path = Path(game["video_path"])

    finder_be = faces_be = None
    if backend == "mps":
        finder_be = _get_mps
        faces_be = _get_mps
    elif backend in ("int8", "int8qop"):
        import onnxruntime as ort
        suf = "_int8qop.onnx" if backend == "int8qop" else "_int8.onnx"
        class OrtWrap:
            def __init__(self, p):
                q = ROOT / "build/antigravity-vision/outputs/models_int8" / (Path(p).stem + suf)
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = threads
                self.sess = ort.InferenceSession(str(q), opts, providers=["CPUExecutionProvider"])
                self.in_name = self.sess.get_inputs()[0].name
            def setInput(self, x): self.x = x
            def forward(self): return self.sess.run(None, {self.in_name: self.x})[0]
        finder_be = OrtWrap
        faces_be = OrtWrap

    rows = []
    call_stats = []
    t0 = time.perf_counter()
    for row, cstat, _ in run_optimized_stream(
        video_path, weights, engine, cfg, finder_backend=finder_be, faces_backend=faces_be
    ):
        rows.append(row)
        call_stats.append(cstat)
    wall_s = time.perf_counter() - t0
    live_turns = [t["live"] for t in engine.trace.values()]
    live_calls = engine.live_calls

    # Compute workload stats
    total_finder_mpx = sum(h * w / 1e6 for cs in call_stats for h, w in cs["finder_shapes"])
    total_faces_crops = sum(b for cs in call_stats for b in cs["faces_batches"])
    mode_counts = {}
    for cs in call_stats:
        mode_counts[cs["mode"]] = mode_counts.get(cs["mode"], 0) + 1

    # Evaluate accuracy + simulated real-time across all Android latency profiles
    profile_evals = {}
    for pname, prof in ANDROID_PROFILES.items():
        durs = [estimate_frame_ms(cs, prof) for cs in call_stats]
        profile_evals[pname] = score_realtime_game(
            game, rows, live_turns, live_calls, durs, enforce_ttl=False
        )
    # Also evaluate with actual Mac durations
    mac_durs = [cs["mac_ms"] for cs in call_stats]
    profile_evals["mac_measured"] = score_realtime_game(
        game, rows, live_turns, live_calls, mac_durs, enforce_ttl=False
    )

    result = {
        "clip": game["clip"],
        "config": cfg.name,
        "frames": len(rows),
        "wall_s": round(wall_s, 2),
        "finder_mpx_per_frame": round(total_finder_mpx / len(rows), 4),
        "faces_crops_per_frame": round(total_faces_crops / len(rows), 2),
        "faces_cached_total": sum(cs["faces_cached"] for cs in call_stats),
        "faces_inferred_total": sum(cs["faces_inferred"] for cs in call_stats),
        "faces_1rot_total": sum(cs["faces_1rot"] for cs in call_stats),
        "faces_4rot_total": sum(cs["faces_4rot"] for cs in call_stats),
        "mode_counts": mode_counts,
        "call_stats": call_stats,
        "profiles": profile_evals,
    }
    if out_dir:
        out_path = Path(out_dir) / f"{cfg.name}__{game['clip']}.json"
        out_path.write_text(json.dumps(result, ensure_ascii=False))
    return result


def load_games(cohort: str, clips: list[str] | None):
    if cohort == "dev":
        games = manifest.load_manifest(include_blind_paths=False)["DEV_CS"]
    elif cohort == "regression":
        games = regression.cohorts()["regression"]
    elif cohort == "demo4":
        dev = {g["clip"]: g for g in manifest.load_manifest(include_blind_paths=False)["DEV_CS"]}
        ids = [Path(source.CLIPS[k][1]).name for k in ("motion", "table", "cover", "response")]
        games = [dev[c] for c in ids]
    elif cohort == "demo2":
        dev = {g["clip"]: g for g in manifest.load_manifest(include_blind_paths=False)["DEV_CS"]}
        ids = [Path(source.CLIPS[k][1]).name for k in ("motion", "table")]
        games = [dev[c] for c in ids]
    else:
        raise ValueError(cohort)
    if clips:
        games = [g for g in games if g["clip"] in clips]
    return games


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", choices=("demo2", "demo4", "dev", "regression"), default="demo2")
    ap.add_argument("--clip", action="append")
    ap.add_argument("--preset", action="append", choices=list(PRESETS), required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--backend", choices=("opencv", "mps", "int8", "int8qop"), default="mps")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    games = load_games(args.cohort, args.clip)
    tasks = [(g, asdict(PRESETS[p]), args.threads, str(args.out), args.backend, args.resume) for p in args.preset for g in games]

    results_by_preset = {p: [] for p in args.preset}
    if args.workers == 1:
        iterator = (run_one(t) for t in tasks)
        for res in iterator:
            results_by_preset[res["config"]].append(res)
            p_mean = res["profiles"]["xnn4_40f_mean"]["timing"]["frame_ms_mean"]
            print(
                f"[{res['config']:16s}] {res['clip']} f={res['frames']} wall={res['wall_s']}s "
                f"finder={res['finder_mpx_per_frame']:.3f}Mpx/f faces={res['faces_crops_per_frame']:.1f}crops/f "
                f"modes={res['mode_counts']} est_xnn4={p_mean:.1f}ms "
                f"board={res['profiles']['xnn4_40f_mean']['score']['board_exact_rate']:.2f} "
                f"calls={res['profiles']['xnn4_40f_mean']['score']['call_exact_hits']}/{res['profiles']['xnn4_40f_mean']['score']['positive_opps']}",
                flush=True,
            )
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for res in pool.map(run_one, tasks):
                results_by_preset[res["config"]].append(res)
                p_mean = res["profiles"]["xnn4_40f_mean"]["timing"]["frame_ms_mean"]
                print(
                    f"[{res['config']:16s}] {res['clip']} f={res['frames']} wall={res['wall_s']}s "
                    f"finder={res['finder_mpx_per_frame']:.3f}Mpx/f faces={res['faces_crops_per_frame']:.1f}crops/f "
                    f"modes={res['mode_counts']} est_xnn4={p_mean:.1f}ms "
                    f"board={res['profiles']['xnn4_40f_mean']['score']['board_exact_rate']:.2f} "
                    f"calls={res['profiles']['xnn4_40f_mean']['score']['call_exact_hits']}/{res['profiles']['xnn4_40f_mean']['score']['positive_opps']}",
                    flush=True,
                )

    summary = {}
    print("\n================ ABLATION SUMMARY ================")
    for p in args.preset:
        items = results_by_preset[p]
        f_mpx = mean(r["finder_mpx_per_frame"] for r in items)
        f_crp = mean(r["faces_crops_per_frame"] for r in items)
        s_40 = aggregate_realtime([r["profiles"]["xnn4_40f_mean"] for r in items])
        s_un = aggregate_realtime([r["profiles"]["xnn4_unthrottled"] for r in items])
        s_th = aggregate_realtime([r["profiles"]["xnn4_throttled"] for r in items])
        summary[p] = {
            "finder_mpx_per_frame": round(f_mpx, 4),
            "faces_crops_per_frame": round(f_crp, 2),
            "xnn4_unthrottled": s_un,
            "xnn4_40f_mean": s_40,
            "xnn4_throttled": s_th,
        }
        print(
            f"{p:16s} | fdr={f_mpx:.3f}Mpx fc={f_crp:4.1f} | "
            f"board={s_40['board_exact']} opt={s_40['optimal_turns']} call={s_40['call_exact']} fp={s_40['call_fp']} sp={s_40['spurious_calls']} res={s_40['residual_frame']} | "
            f"xnn4_unth={s_un['frame_ms_mean']:5.1f}ms(bk={s_un['backlog_max_ms']:6.0f}) "
            f"xnn4_40f={s_40['frame_ms_mean']:5.1f}ms(bk={s_40['backlog_max_ms']:6.0f}) "
            f"play>0={s_40['play_timely_gt0']} call>0={s_40['call_timely_gt0']}"
        )
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
