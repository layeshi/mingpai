#!/usr/bin/env bash
# Controlled back-to-back A/B/A + Sustained 5 Hz Paced & 100% Burst Stability Test on vivo X Fold6.
# Runs baseline(pre) -> P3 paced 400f (80s @ 5Hz) -> P3 burst 200f -> P1 paced 200f (40s @ 5Hz) -> baseline(post)
# in a single uninterrupted session with pre/post thermal, wakefulness, and CPU freq telemetry.
set -euo pipefail

ROOT="/Users/mac/images/projects/AI-glass"
ADB="${ROOT}/build/android/platform-tools/adb"
OUT_DIR="${ROOT}/build/antigravity-vision/outputs/android_sustained"
mkdir -p "$OUT_DIR"

RDIR=$("$ADB" shell "mktemp -d /data/local/tmp/mjvision_ag.XXXXXX" | tr -d '\r')
trap '"$ADB" shell "rm -rf $RDIR" >/dev/null 2>&1 || true' EXIT
echo "Remote workdir: $RDIR"

"$ADB" shell "mkdir -p $RDIR/models $RDIR/in_base $RDIR/in_p1 $RDIR/in_p3"
"$ADB" push \
  "${ROOT}/build/antigravity-vision/outputs/android_bench" \
  "${ROOT}/build/phone-cs2.a4lIzz/vision/jni/arm64-v8a/libonnxruntime.so" \
  "$RDIR/" >/dev/null
"$ADB" push \
  "${ROOT}/build/companion/weights/finder_v24.onnx" \
  "${ROOT}/build/companion/weights/faces_v24.onnx" \
  "${ROOT}/build/v23/weights/action_v23.onnx" \
  "${ROOT}/build/v23/weights/strip_v23.onnx" \
  "${ROOT}/build/antigravity-vision/outputs/models_int8/finder_v24_int8qop.onnx" \
  "${ROOT}/build/antigravity-vision/outputs/models_int8/faces_v24_int8qop.onnx" \
  "$RDIR/models/" >/dev/null
"$ADB" push "${ROOT}/build/phone-cs2.a4lIzz/vision/inputs/." "$RDIR/in_base/" >/dev/null
"$ADB" push "${ROOT}/build/antigravity-vision/outputs/opt40_P1/inputs/." "$RDIR/in_p1/" >/dev/null
"$ADB" push "${ROOT}/build/antigravity-vision/outputs/opt40_P3/inputs/." "$RDIR/in_p3/" >/dev/null
"$ADB" shell "chmod +x $RDIR/android_bench"

snap() {
  "$ADB" shell '
    echo "time=$(date +%s)"
    dumpsys battery | grep -E "level:|temperature:|status:" || true
    dumpsys thermalservice 2>/dev/null | grep -E "Current thermal status|Thermal Status" | head -n 4 || true
    dumpsys power | grep -E "mWakefulness=|Display Power" | head -n 4 || true
    for c in /sys/devices/system/cpu/cpu[0-7]; do
      f=$(cat $c/cpufreq/scaling_cur_freq 2>/dev/null || echo NA)
      printf "%s=%s " $(basename $c) "$f"
    done
    echo ""
  ' | tr -d '\r' > "$1"
}

run_case() {
  local name="$1"
  local indir="$2"
  local flags="$3"
  echo ">>> [$name] ($flags)"
  snap "${OUT_DIR}/${name}_pre.state"
  local t0=$(date +%s)
  "$ADB" shell "cd $RDIR/$indir && LD_LIBRARY_PATH=$RDIR $RDIR/android_bench --model-dir $RDIR/models $flags" \
    > "${OUT_DIR}/${name}.log" 2> "${OUT_DIR}/${name}.err"
  local t1=$(date +%s)
  snap "${OUT_DIR}/${name}_post.state"
  awk -v nm="$name" -v wall="$((t1 - t0))" '
    /^RUN / && $2!="warm" { f[$2]+=$5; n++ }
    END {
      s=0; c=0; le200=0; mx=0;
      for (k in f) { s+=f[k]; c++; if (f[k]<=200.0) le200++; if (f[k]>mx) mx=f[k]; }
      if (c>0) printf "  %s: calls=%d frames=%d mean=%.1fms max=%.1fms <=200=%d/%d wall=%ds\n", nm, n, c, s/c, mx, le200, c, wall;
    }
  ' "${OUT_DIR}/${name}.log"
}

# 1. Baseline PRE control (exact Codex setup: XNN4 FP32 padded)
run_case "s01_base_xnn4_pre" "in_base" "--backend xnn --threads 4 --spin 0 --shape padded --plan order.txt"

# 2. P3_w768_rot1 INT8 QOp 6t — 400 frames PACED at 5 Hz (80 seconds continuous real-time Mahjong!)
run_case "s02_p3_cpu6_int8_paced400" "in_p3" "--backend cpu --threads 6 --small-threads 2 --spin 1 --shape dynamic --suffix _int8qop --plan order.txt --repeat 10 --pace-ms 200"

# 3. P3_w768_rot1 INT8 QOp 6t — 200 frames UNPACED 100% burst thermal stress!
run_case "s03_p3_cpu6_int8_burst200" "in_p3" "--backend cpu --threads 6 --small-threads 2 --spin 1 --shape dynamic --suffix _int8qop --plan order.txt --repeat 5 --pace-ms 0"

# 4. P1_w1024_rot1 INT8 QOp 8t — 200 frames PACED at 5 Hz (40 seconds full 1024x576!)
run_case "s04_p1_cpu8_int8_paced200" "in_p1" "--backend cpu --threads 8 --small-threads 2 --spin 1 --shape dynamic --suffix _int8qop --plan order.txt --repeat 5 --pace-ms 200"

# 5. Baseline POST control (verify same thermal/wake baseline after sustained run!)
run_case "s05_base_xnn4_post" "in_base" "--backend xnn --threads 4 --spin 0 --shape padded --plan order.txt"

echo "ALL SUSTAINED & A/B/A TESTS COMPLETE."
