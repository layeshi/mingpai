# Android Real-Time Vision Optimization (`exp/android-vision-realtime`)

Independent analysis, optimization, quantization, real-device benchmarking, and closed-loop real-time validation for AI-glass Mahjong companion vision (`finder_v24`, `faces_v24`, `action_v23`, `strip_v23`).

> Isolation note: All code lives on branch `exp/android-vision-realtime` inside `build/antigravity-vision/repo`, and all outputs live in `build/antigravity-vision/outputs/`. Main repository working tree, formal acceptance docs, phone APKs, and un-scored blind sets are strictly untouched.

## Core Optimization Stack (`P3_w768_rot1 + INT8 QOp MLAS`)

Three orthogonal, zero-retraining, strictly causal optimizations (each validated independently):

1. **Confidence-Gated 1-Rotation → 4-Rotation Face Recognition (`adaptive_rot=True, rot_thresh=0.992`)**:
   - Baseline `faces_v24` runs 4× 90°-rotated crops for every visible tile on every frame (`~46.5 crops/frame`), even though ~97% of tiles are upright or already confidently recognized in 1 pass.
   - Optimization runs 1 upright crop per tile first; any tile with `top1_prob < 0.992` (above `engine.py`'s `0.99` single-frame landing gate) automatically falls back to the exact baseline 4-rotation average.
   - Cuts `faces_v24` calls by **−66%** (`46.5 → 15.8–16.0 crops/frame`) with zero cache state and zero accuracy loss.

2. **Native 16:9 Resolution Scaling for Finder (`finder_width=768`, exact `768×432`)**:
   - `finder_v24` is trained across `0.72–1.35×` scale augmentation, and `768×432` is an exact multiple of 16 (`16:9`, zero bottom padding unlike `832×468→480`).
   - Reduces `finder_v24` compute from `52.78 GFLOPs` to `29.69 GFLOPs` (**−43.8%**) and ARM64 bilinear resize overhead from `12.77 ms` to `6.71 ms`.
   - Built-in local `160×160` rescan in `v23_perception.proposals()` automatically preserves small distant opponent melds.
   - Full-resolution fallback `P1_w1024_rot1` (`1024×576` + adaptive 1-rot) is also provided for devices with extra headroom.

3. **Static INT8 QOperator Quantization (`QLinearConv`) + Native ORT CPU EP (ARM64 MLAS `sdot`/`i8mm`)**:
   - Calibrated strictly on the 14 frozen `calibration_walls` images from `TRAIN_CAL_VISION` (`quantize_models.py`, zero dev/regression/blind leakage).
   - Shrinks `finder_v24 + faces_v24` from **20.44 MB → 5.27 MB (−74.2%)**, eliminates XNNPACK's fixed-shape session duplication (`7 → 4` sessions, peak `VmHWM` **312.9 → 139.7 MiB**, **−55.4%**), and unlocks multi-threaded ARM64 MLAS INT8 execution with dynamic batch sizes (zero padding waste).
   - Uses single-pool ORT CPU EP (`--backend cpu --threads 6 --small-threads 2 --shape dynamic --suffix _int8qop`), avoiding XNNPACK FP16 corruption (v1.22.0), Android 17 NNAPI fallback (4.3–7.6 s), and dual-pool thread contention.

## File Map

- `optimized_vision.py`: Composable, strictly causal optimized vision pipeline (`OptConfig`, `run_optimized_stream`).
- `quantize_models.py`: Leak-free static INT8 QDQ & QOperator + FP16 conversion calibrated strictly on frozen `calibration_walls`.
- `android_bench.cpp` / `run_android_bench.sh` / `run_android_sustained.sh`: Multi-backend ARM64 ONNX Runtime benchmark harness supporting CPU/XNNPACK/NNAPI, thread counts, core affinity, spinning, dynamic/padded shapes, `--repeat` / `--pace-ms` sustained 5 Hz pacing, output dumping, and `VmHWM`/`VmRSS` memory telemetry.
- `prepost_bench.cpp`: Standalone ARM64 C++ benchmark for resize, heatmap peak decode, and `48×48` quad warp overhead.
- `export_opt40.py`: Exports real 40-frame tensor inputs + Mac FP32 reference outputs for optimized presets (`P1`, `P3`, `P4`).
- `verify_android_outputs.py`: Strict cross-device output verifier (finder IoU & corner error, faces/action/strip argmax parity, NaN/Inf and shape truncation guards).
- `realtime_eval.py` / `realtime_drop_eval.py`: Independent 5 Hz wall-clock FIFO queue and closed-loop frame-dropping evaluators with per-call-type (`CHI`/`PENG`/`GANG`/`HU`) deadline audits.
- `run_ablation.py` / `run_full_validation.py` / `mps_runner.py`: Controlled cohort ablation & validation runners (strictly separating `demo4`, scored C5 `regression`, and `DEV_CS`; never accessing un-scored blind sets).
- `build_evidence_tables.py` / `generate_report_tables.py`: Parses raw vivo X Fold6 logs, fits empirical latency models, and produces final JSON & Markdown evidence tables.

## Reproducible Commands

```bash
# 1. Quantize finder_v24 & faces_v24 (strictly calibrated on 14 TRAIN_CAL_VISION calibration_walls)
PYTHONPATH=build/external-env/lib/python3.12/site-packages:build/companion/v13/bench-env:build/lab/lib/python3.12/site-packages:build/v123/onnx \
.venv/bin/python -B build/antigravity-vision/repo/brain/vision/android_rt/quantize_models.py

# 2. Export real 40-frame optimized workloads (P1, P3, P4)
VECLIB_MAXIMUM_THREADS=1 .venv/bin/python -B build/antigravity-vision/repo/brain/vision/android_rt/export_opt40.py

# 3. Compile ARM64 Android benchmarks (NDK r27d)
CLANG=build/android/android-ndk-r27d/toolchains/llvm/prebuilt/darwin-x86_64/bin/aarch64-linux-android29-clang++
"$CLANG" -O3 -std=c++17 -I build/phone-cs2.a4lIzz/vision/headers \
  build/antigravity-vision/repo/brain/vision/android_rt/android_bench.cpp \
  -L build/phone-cs2.a4lIzz/vision/jni/arm64-v8a -lonnxruntime -Wl,-rpath,'$ORIGIN' \
  -o build/antigravity-vision/outputs/android_bench

# 4. Run sustained 5 Hz paced (400 frames = 80s), burst (200 frames), and A/B/A baseline control on vivo X Fold6
bash build/antigravity-vision/repo/brain/vision/android_rt/run_android_sustained.sh

# 5. Verify cross-device INT8 QOp output parity vs Mac FP32
.venv/bin/python -B build/antigravity-vision/repo/brain/vision/android_rt/verify_android_outputs.py \
  --manifest build/antigravity-vision/outputs/opt40_P3/manifest.json \
  --ref-dir build/antigravity-vision/outputs/opt40_P3 \
  --out-dir build/antigravity-vision/outputs/android_opt40_P3/out_p3_cpu8_int8qop

# 6. Run actual INT8 QOp end-to-end validation on scored C5 regression (10 games) or DEV_CS (36 games)
PYTHONPATH=build/external-env/lib/python3.12/site-packages:build/companion/v13/bench-env:build/lab/lib/python3.12/site-packages:build/v123/onnx \
VECLIB_MAXIMUM_THREADS=1 .venv/bin/python -B build/antigravity-vision/repo/brain/vision/android_rt/run_ablation.py \
  --cohort regression --backend int8qop --workers 2 --threads 2 --resume \
  --preset P3_w768_rot1 --preset P1_w1024_rot1 \
  --out build/antigravity-vision/outputs/validation_int8qop_reg10
```
