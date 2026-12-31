#!/bin/bash
# Controlled, alternating vivo X Fold6 (V2545A) multi-backend benchmark runner.
# - Read-only references to build/phone-cs2.a4lIzz/vision/inputs and weights.
# - Never modifies system settings or installs/overwrites apps.
# - Cleans up /data/local/tmp/mjvision_ag.* on exit.
set -euo pipefail

ROOT="/Users/mac/images/projects/AI-glass"
ADB="$ROOT/build/android/platform-tools/adb"
ORIG="$ROOT/build/phone-cs2.a4lIzz/vision"
OUT="${1:-$ROOT/build/antigravity-vision/outputs/android_runs}"
BENCH="$ROOT/build/antigravity-vision/outputs/android_bench"
INT8_DIR="$ROOT/build/antigravity-vision/outputs/models_int8"
FP16_DIR="$ROOT/build/antigravity-vision/outputs/models_fp16"
PLAN_MODE="${2:-baseline40}"   # baseline40 | opt40 | custom

mkdir -p "$OUT"

MODEL="$("$ADB" -d shell getprop ro.product.model | tr -d '\r')"
if [ "$MODEL" != "V2545A" ]; then
  echo "ERROR: Expected V2545A, got '$MODEL'" >&2
  exit 1
fi

D="$("$ADB" -d shell mktemp -d /data/local/tmp/mjvision_ag.XXXXXX | tr -d '\r')"
[[ "$D" =~ ^/data/local/tmp/mjvision_ag\.[a-zA-Z0-9]{6}$ ]] || exit 1
echo "Remote workdir: $D"
trap '"$ADB" -d shell "rm -rf $D" >/dev/null 2>&1 || true' EXIT

# Collect full device CPU topology & initial thermal/power telemetry
"$ADB" -d shell '
  echo "=== DEVICE ==="
  getprop ro.product.model
  getprop ro.soc.model
  getprop ro.build.version.release
  getprop ro.build.version.sdk
  cat /proc/self/cpuset
  echo "=== CPU TOPOLOGY ==="
  for c in /sys/devices/system/cpu/cpu[0-9]*; do
    printf "%s max=%s cur=%s gov=%s midr=%s\n" \
      "$(basename "$c")" \
      "$(cat "$c/cpufreq/cpuinfo_max_freq" 2>/dev/null || echo NA)" \
      "$(cat "$c/cpufreq/scaling_cur_freq" 2>/dev/null || echo NA)" \
      "$(cat "$c/cpufreq/scaling_governor" 2>/dev/null || echo NA)" \
      "$(cat "$c/regs/identification/midr_el1" 2>/dev/null || echo NA)"
  done
  echo "=== NNAPI / VENDOR ==="
  ls /vendor/lib64/*neuron* /vendor/lib64/*nnapi* /vendor/lib64/*apusys* 2>/dev/null | head -n 20 || true
' > "$OUT/device_topology.txt"
cat "$OUT/device_topology.txt"

# Push binary, ORT lib, FP32 models, and (if present) INT8 models
"$ADB" -d push "$BENCH" "$ORIG/jni/arm64-v8a/libonnxruntime.so" \
  "$ROOT/build/companion/weights/finder_v24.onnx" \
  "$ROOT/build/companion/weights/faces_v24.onnx" \
  "$ROOT/build/v23/weights/action_v23.onnx" \
  "$ROOT/build/v23/weights/strip_v23.onnx" \
  "$D/" >/dev/null
"$ADB" -d shell "chmod 755 $D/android_bench && mkdir -p $D/out"

if [ -f "$INT8_DIR/finder_v24_int8.onnx" ] && [ -f "$INT8_DIR/faces_v24_int8.onnx" ]; then
  "$ADB" -d push "$INT8_DIR"/*.onnx "$D/" >/dev/null
fi
if [ -f "$FP16_DIR/finder_v24_fp16.onnx" ] && [ -f "$FP16_DIR/faces_v24_fp16.onnx" ]; then
  "$ADB" -d push "$FP16_DIR"/*.onnx "$D/" >/dev/null
fi

if [ "$PLAN_MODE" = "baseline40" ]; then
  "$ADB" -d push "$ORIG/inputs/." "$D/" >/dev/null
  "$ADB" -d push "$ORIG/short.txt" "$D/short.txt" >/dev/null
  "$ADB" -d shell "cp $D/order.txt $D/plan-full.txt"
elif [ "$PLAN_MODE" = "opt40" ]; then
  OPT_IN="$ROOT/build/antigravity-vision/outputs/opt40_inputs"
  "$ADB" -d push "$OPT_IN/." "$D/" >/dev/null
elif [ -d "$PLAN_MODE" ]; then
  "$ADB" -d push "$PLAN_MODE/." "$D/" >/dev/null
fi

record_state() {
  local tag="$1"
  "$ADB" -d shell '
    dumpsys battery | grep -E "USB powered|^  temperature:|^  level:"
    dumpsys thermalservice | grep "Thermal Status:"
    dumpsys power | grep -E "mWakefulness=|Display Power:" | head -n 4
    printf "freqs:"
    for c in /sys/devices/system/cpu/cpu[0-9]*; do
      printf " %s=%s" "$(basename "$c")" "$(cat "$c/cpufreq/scaling_cur_freq" 2>/dev/null || echo NA)"
    done
    echo ""
  ' > "$OUT/${tag}.state"
}

run_case() {
  local tag="$1"; shift
  local save="${SAVE_OUT:-0}"
  echo ">>> Running $tag ($*)"
  record_state "${tag}_pre"
  if grep -qE 'Thermal Status: [3-6]' "$OUT/${tag}_pre.state"; then
    echo "WARNING: High thermal status before $tag, cooling 20s..."
    sleep 20
    record_state "${tag}_pre"
  fi
  "$ADB" -d shell "cd $D && rm -rf out && mkdir out && LD_LIBRARY_PATH=$D ./android_bench $* --save $save" \
    > "$OUT/${tag}.log" 2> "$OUT/${tag}.err" || {
      echo "FAILED $tag (see $OUT/${tag}.err)"
      cat "$OUT/${tag}.err"
      return 0
    }
  record_state "${tag}_post"
  if [ "$save" = "1" ]; then
    rm -rf "$OUT/out_${tag}"
    "$ADB" -d pull "$D/out" "$OUT/out_${tag}" >/dev/null
  fi
  awk '$1=="RUN" && $2!="warm" {f[$2]+=$5; tot+=$5; c++} END {n=0; for(k in f) n++; if(n>0) printf "  %s: calls=%d frames=%d mean=%.1f ms\n", "'"$tag"'", c, n, tot/n}' "$OUT/${tag}.log"
}

shift 2 || true
for spec in "$@"; do
  # Format: tag|args|save
  IFS='|' read -r tag args save <<< "$spec"
  SAVE_OUT="${save:-0}" run_case "$tag" $args
done
