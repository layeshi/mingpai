#!/bin/bash
set -euo pipefail
unset CDPATH
SRC="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SRC/../../.." && pwd)"
OUT="${MINGJU_ROKID_OUT:-$ROOT/build/rokid-probe}"

# 在 mkdir 前解析相对路径和符号链接，避免在源码树内创建输出目录。
OUT="$(python3 -IB -c '
import sys
from pathlib import Path
src, out = (Path(p).resolve() for p in sys.argv[1:])
if any(p.exists() and p.samefile(src) for p in (out, *out.parents)):
    sys.exit("MINGJU_ROKID_OUT 不能指向探针源码目录或其子目录")
for name in ("probe.jar", "classes.dex", "base.apk", "aligned.apk",
             "rokid-probe.apk", "rokid-probe.apk.idsig", "debug.jks"):
    path = out / name
    if path.is_symlink() or (path.exists() and path.stat().st_nlink > 1):
        sys.exit(f"拒绝使用链接文件 {path}")
print(out)
' "$SRC" "$OUT")"

source "$ROOT/build/android/env.sh"
BT="$(dirname "$D8")"
JAR="$ANDROID_HOME/platforms/android-35/android.jar"
STD="$(find "$KOTLIN_LIB" -name 'kotlin-stdlib-[0-9]*.jar' | sed -n '1p')"

mkdir -p "$OUT"
cd "$OUT"
java -cp "$KOTLIN_LIB/*" org.jetbrains.kotlin.cli.jvm.K2JVMCompiler \
  -no-reflect -no-stdlib \
  -classpath "$STD:$JAR" \
  "$SRC/ProbeActivity.kt" \
  -d "$OUT/probe.jar"

"$BT/d8" --min-api 31 --lib "$JAR" --output "$OUT" "$OUT/probe.jar" "$STD"
"$BT/aapt2" link -I "$JAR" --manifest "$SRC/AndroidManifest.xml" -o "$OUT/base.apk"
zip -q base.apk classes.dex
"$BT/zipalign" -f 4 "$OUT/base.apk" "$OUT/aligned.apk"

if [ ! -f "$OUT/debug.jks" ]; then
  keytool -genkeypair -keystore "$OUT/debug.jks" -storepass android -keypass android \
    -alias debug -keyalg RSA -validity 3650 -dname CN=MingjuRokidProbe
fi

"$BT/apksigner" sign --ks "$OUT/debug.jks" --ks-pass pass:android \
  --out "$OUT/rokid-probe.apk" "$OUT/aligned.apk"
"$BT/apksigner" verify "$OUT/rokid-probe.apk"
ls -lh "$OUT/rokid-probe.apk"
