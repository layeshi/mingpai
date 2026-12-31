#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
out="${MINGJU_OUTPUT:-$PWD/build/practice}"
bt=$(dirname "${D8:?Android build-tools d8}")
jar="${ANDROID_JAR:-$ANDROID_HOME/platforms/android-35/android.jar}"
lib="${KOTLIN_LIB:?Kotlin compiler directory}"
std=$(find "$lib" -name 'kotlin-stdlib-[0-9]*.jar' | head -1)
mkdir -p "$out/lib/arm64-v8a" "$out/assets"
cmake -S brain -B "$out/native" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK_HOME/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-31
cmake --build "$out/native" --target mingju -j 4
cp "$out/native/libmingju.so" "$out/lib/arm64-v8a/"
cp brain/vendor/mahjong/LICENSE brain/vendor/LICENSE.PyMahjongGB "$out/assets/"
cp docs/mahjong-brain/11-practice.md "$out/assets/rules.txt"
cp docs/mahjong-brain/12-changsha-training-rules.md "$out/assets/cs-v2.txt"
java -cp "$lib/*" org.jetbrains.kotlin.cli.jvm.K2JVMCompiler -no-reflect -no-stdlib \
    -classpath "$std:$jar" brain/kotlin/Brain.kt brain/mobile/*.kt -d "$out/practice.jar"
"$bt/d8" --min-api 31 --lib "$jar" --output "$out" "$out/practice.jar" "$std"
"$bt/aapt2" link -I "$jar" --manifest brain/mobile/AndroidManifest.xml -o "$out/base.apk"
cd "$out"
zip -q base.apk classes.dex lib/arm64-v8a/libmingju.so assets/LICENSE* assets/rules.txt assets/cs-v2.txt
"$bt/zipalign" -f 4 base.apk aligned.apk
if [ ! -f debug.jks ]; then
    keytool -genkeypair -keystore debug.jks -storepass android -keypass android -alias debug -keyalg RSA -validity 3650 -dname CN=MingjuDebug
fi
"$bt/apksigner" sign --ks debug.jks --ks-pass pass:android --out mingju.apk aligned.apk
"$bt/apksigner" verify mingju.apk
ls -lh "$out/mingju.apk"
