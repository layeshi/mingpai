#!/bin/sh
# Usage: sh brain/tests/android.sh /absolute/path/to/host/build [build-only]
set -eu
cd "$(dirname "$0")/.."
host=${1:?host build directory}
ndk=${ANDROID_NDK_HOME:?set ANDROID_NDK_HOME}
lib=${KOTLIN_LIB:?set KOTLIN_LIB to the Gradle Kotlin compiler directory}
out="$host/android"
cmake -S . -B "$out" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE="$ndk/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-31
cmake --build "$out" --target mingju --parallel 4
file "$out/libmingju.so"
python3 tests/test_views.py "$host/mingju_check" "$out/views.tsv"
std=$(find "$lib" -name 'kotlin-stdlib-[0-9]*.jar' | head -1)
java -cp "$lib/*" org.jetbrains.kotlin.cli.jvm.K2JVMCompiler -no-reflect -no-stdlib \
    -classpath "$std" kotlin/Brain.kt tests/Parity.kt -d "$out/Parity.jar"
java -Djava.library.path="$host" -cp "$out/Parity.jar:$std" mingju.ParityKt "$out/views.tsv" > "$out/host.log"
tail -1 "$out/host.log"
"${D8:-d8}" --min-api 31 --output "$out" "$out/Parity.jar" "$std"
if [ "${2-}" = build-only ]; then exit 0; fi
adb get-serialno
adb shell getprop ro.build.fingerprint
adb shell getprop ro.product.cpu.abi
remote=$(adb shell mktemp -d /data/local/tmp/mingju.XXXXXX | tr -d '\r')
case "$remote" in /data/local/tmp/mingju.??????) ;; *) exit 1;; esac
trap 'adb shell "rm -rf $remote"' EXIT
adb push "$out/views.tsv" "$out/classes.dex" "$out/libmingju.so" "$remote/"
adb shell "cd $remote && chmod 444 classes.dex && CLASSPATH=$remote/classes.dex app_process -Djava.library.path=$remote /system/bin mingju.ParityKt $remote/views.tsv" > "$out/device.log"
diff -u "$out/host.log" "$out/device.log"
tail -1 "$out/device.log"
