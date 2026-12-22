#!/bin/bash
set -eu
: "${ANDROID_SERIAL:?select device}"
cd "$(dirname "$0")/../.."
out=build/practice
for dir in build/p7 "$out/native"; do
    cmake -S brain -B "$dir"
    cmake --build "$dir" --target logits_probe -j 4
done
remote=$(adb shell mktemp -d /data/local/tmp/mingju.XXXXXX | tr -d '\r')
case "$remote" in /data/local/tmp/mingju.??????) ;; *) exit 1;; esac
trap 'adb shell "rm -rf $remote"' EXIT
adb push "$out/native/logits_probe" build/models/s2-*.bin "$remote/"
for name in s2-8.bin s2-16.bin; do
    adb shell "cd $remote && ./logits_probe $name" > "$out/$name.txt"
done
python3 brain/lab/parity.py build/upstream build/models build/p7/logits_probe "$out" > "$out/parity.json"
cat "$out/parity.json"
