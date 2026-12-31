#!/bin/bash
set -euo pipefail
ROOT="/Users/mac/images/projects/AI-glass"
SRC="$ROOT/build/antigravity-vision/repo/brain/vision/android_rt/fg_bench"
OUT="$ROOT/build/antigravity-vision/outputs/fg_bench"
ORIG="$ROOT/build/phone-cs2.a4lIzz/vision"
source "$ROOT/build/android/env.sh"

BT="$(dirname "$D8")"
JAR="$ANDROID_HOME/platforms/android-35/android.jar"
STD="$(find "$KOTLIN_LIB" -name 'kotlin-stdlib-[0-9]*.jar' | head -1)"
CXX="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/darwin-x86_64/bin/aarch64-linux-android31-clang++"

mkdir -p "$OUT/lib/arm64-v8a"
"$CXX" -std=c++17 -O3 -shared -fPIC -static-libstdc++ \
  -I"$ORIG/headers" \
  "$SRC/bench_jni.cpp" \
  -L"$ORIG/jni/arm64-v8a" -lonnxruntime \
  -o "$OUT/lib/arm64-v8a/libvisionbench.so"
cp "$ORIG/jni/arm64-v8a/libonnxruntime.so" "$OUT/lib/arm64-v8a/"

java -cp "$KOTLIN_LIB/*" org.jetbrains.kotlin.cli.jvm.K2JVMCompiler -no-reflect -no-stdlib \
  -classpath "$STD:$JAR" "$SRC/MainActivity.kt" -d "$OUT/bench.jar"
"$BT/d8" --min-api 31 --lib "$JAR" --output "$OUT" "$OUT/bench.jar" "$STD"
"$BT/aapt2" link -I "$JAR" --manifest "$SRC/AndroidManifest.xml" -o "$OUT/base.apk"
cd "$OUT"
zip -q base.apk classes.dex lib/arm64-v8a/libvisionbench.so lib/arm64-v8a/libonnxruntime.so
"$BT/zipalign" -f 4 base.apk aligned.apk
if [ ! -f debug.jks ]; then
  keytool -genkeypair -keystore debug.jks -storepass android -keypass android -alias debug -keyalg RSA -validity 3650 -dname CN=VisionBenchDebug
fi
"$BT/apksigner" sign --ks debug.jks --ks-pass pass:android --out visionbench.apk aligned.apk
"$BT/apksigner" verify visionbench.apk
ls -lh "$OUT/visionbench.apk"
