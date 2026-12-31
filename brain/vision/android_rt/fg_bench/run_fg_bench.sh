#!/bin/bash
# Foreground Activity (top-app) benchmark runner for cn.mingju.visionbench.
# Only run after explicit user authorization to install cn.mingju.visionbench.
set -euo pipefail

ROOT="/Users/mac/images/projects/AI-glass"
ADB="$ROOT/build/android/platform-tools/adb"
APK="$ROOT/build/antigravity-vision/outputs/fg_bench/visionbench.apk"
ORIG="$ROOT/build/phone-cs2.a4lIzz/vision"
INT8_DIR="$ROOT/build/antigravity-vision/outputs/models_int8"
FP16_DIR="$ROOT/build/antigravity-vision/outputs/models_fp16"
OUT="${1:-$ROOT/build/antigravity-vision/outputs/android_fg}"
PLAN_MODE="${2:-baseline40}"

PKG="cn.mingju.visionbench"
EXT="/sdcard/Android/data/$PKG/files"
mkdir -p "$OUT"

if [ "${INSTALL_APK:-0}" = "1" ]; then
  "$ADB" -d install -r "$APK"
fi

"$ADB" -d shell "mkdir -p $EXT/bench"
"$ADB" -d push \
  "$ROOT/build/companion/weights/finder_v24.onnx" \
  "$ROOT/build/companion/weights/faces_v24.onnx" \
  "$ROOT/build/v23/weights/action_v23.onnx" \
  "$ROOT/build/v23/weights/strip_v23.onnx" \
  "$EXT/bench/" >/dev/null

[ -d "$INT8_DIR" ] && "$ADB" -d push "$INT8_DIR"/*.onnx "$EXT/bench/" >/dev/null || true
[ -d "$FP16_DIR" ] && "$ADB" -d push "$FP16_DIR"/*.onnx "$EXT/bench/" >/dev/null || true

if [ "$PLAN_MODE" = "baseline40" ]; then
  "$ADB" -d push "$ORIG/inputs/." "$EXT/bench/" >/dev/null
elif [ "$PLAN_MODE" = "opt40" ]; then
  "$ADB" -d push "$ROOT/build/antigravity-vision/outputs/opt40_inputs/." "$EXT/bench/" >/dev/null
fi

shift 2 || true
for spec in "$@"; do
  # Format: run_id|backend|threads|spin|shape|suffix|save
  IFS='|' read -r run_id backend threads spin shape suffix save <<< "$spec"
  echo ">>> FG $run_id ($backend t=$threads spin=$spin shape=$shape suffix=$suffix)"
  "$ADB" -d shell "rm -f $EXT/${run_id}.done $EXT/${run_id}.log"
  "$ADB" -d shell "dumpsys battery | grep -E 'USB powered|^  temperature:|^  level:'; dumpsys thermalservice | grep 'Thermal Status:'" > "$OUT/${run_id}_pre.state"
  "$ADB" -d shell am start -n "$PKG/visionbench.MainActivity" \
    --es run_id "$run_id" \
    --es backend "$backend" \
    --ei threads "$threads" \
    --ei spin "$spin" \
    --es shape "$shape" \
    --es plan "order.txt" \
    --es suffix "$suffix" \
    --ei save "${save:-0}" >/dev/null
  # Wait for completion sentinel
  for _ in $(seq 1 180); do
    if "$ADB" -d shell "[ -f $EXT/${run_id}.done ]" 2>/dev/null; then break; fi
    sleep 1
  done
  "$ADB" -d pull "$EXT/${run_id}.log" "$OUT/${run_id}.log" >/dev/null
  "$ADB" -d shell "dumpsys battery | grep -E 'USB powered|^  temperature:|^  level:'; dumpsys thermalservice | grep 'Thermal Status:'" > "$OUT/${run_id}_post.state"
  if [ "${save:-0}" = "1" ]; then
    rm -rf "$OUT/out_${run_id}"
    "$ADB" -d pull "$EXT/out_${run_id}" "$OUT/out_${run_id}" >/dev/null
  fi
  awk '$1=="RUN" && $2!="warm" {f[$2]+=$5; tot+=$5; c++} END {n=0; for(k in f) n++; if(n>0) printf "  FG %s: calls=%d frames=%d mean=%.1f ms\n", "'"$run_id"'", c, n, tot/n}' "$OUT/${run_id}.log"
done
