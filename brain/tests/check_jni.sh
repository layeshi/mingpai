#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
out=${1:?Pass an absolute path to a CMake build with desktop JNI enabled}
lib=${KOTLIN_LIB:-}
if [ -z "$lib" ] && command -v kotlinc >/dev/null; then
  kotlinc kotlin/Brain.kt tests/BridgeTest.kt -include-runtime -d "$out/check.jar"
  cp="$out/check.jar"
else
  : "${KOTLIN_LIB:?Set KOTLIN_LIB to the directory containing the Kotlin compiler and standard library jars}"
  std=$(find "$lib" -name 'kotlin-stdlib-[0-9]*.jar' | head -1)
  java -cp "$lib/*" org.jetbrains.kotlin.cli.jvm.K2JVMCompiler -no-reflect -no-stdlib \
    -classpath "$std" kotlin/Brain.kt tests/BridgeTest.kt -d "$out/check.jar"
  cp="$out/check.jar:$std"
fi
java -Djava.library.path="$out" -cp "$cp" mingju.BridgeTestKt \
    "$out/mingju_check" fixtures/concept.view fixtures/sichuan.view
