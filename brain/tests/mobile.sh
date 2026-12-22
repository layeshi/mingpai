#!/bin/bash
# Run after mobile/build.sh and building the desktop JNI target.
set -eu
cd "$(dirname "$0")/../.."
out="${MINGJU_OUTPUT:-$PWD/build/practice}"
std=$(find "$KOTLIN_LIB" -name 'kotlin-stdlib-[0-9]*.jar' | head -1)
duration=${1:-0}
model="${MINGJU_MODELS:-build/models}/s2-16.bin"
: "${ANDROID_SERIAL:?select device}"
adb get-serialno
for key in ro.product.model ro.board.platform ro.build.fingerprint ro.product.cpu.abi; do adb shell getprop "$key"; done > "$out/device.txt"
adb shell 'head -1 /proc/meminfo; settings get system screen_brightness; settings get global airplane_mode_on; dumpsys battery' >> "$out/device.txt"
mkdir -p "$out/test"
java -cp "$KOTLIN_LIB/*" org.jetbrains.kotlin.cli.jvm.K2JVMCompiler -no-reflect -no-stdlib \
    -classpath "$std" brain/kotlin/Brain.kt brain/tests/Mobile.kt -d "$out/test/run.jar"
"$D8" --min-api 31 --output "$out/test" "$out/test/run.jar" "$std"
remote=$(adb shell mktemp -d /data/local/tmp/mingju.XXXXXX | tr -d '\r')
case "$remote" in /data/local/tmp/mingju.??????) ;; *) exit 1;; esac
trap 'adb shell "rm -rf $remote"' EXIT
adb push "$out/test/classes.dex" "$out/native/libmingju.so" "$model" "$remote/"
java -Djava.library.path="${MINGJU_JNI:-build/p7}" -cp "$out/test/run.jar:$std" mingju.MobileKt "$model" 0 > "$out/host.txt" 2>"$out/host.csv"
adb shell "cd $remote && chmod 444 classes.dex && CLASSPATH=$remote/classes.dex app_process -Djava.library.path=$remote /system/bin mingju.MobileKt $remote/s2-16.bin $duration 2>times.csv" > "$out/device-replay.txt"
adb pull "$remote/times.csv" "$out/device.csv"
adb shell dumpsys battery >> "$out/device.txt"
if [ "$duration" = 0 ]; then diff -u "$out/host.txt" "$out/device-replay.txt"; fi
python3 brain/lab/benchmark.py "$out"
