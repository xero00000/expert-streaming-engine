#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STUDIO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_DIR="$(cd "$STUDIO_DIR/.." && pwd)"
BUILD_ARM64="${ESE_ANDROID_BUILD_DIR:-$REPO_DIR/build_android_arm64}"
QAIRT_ROOT="${QAIRT_ROOT:-/home/xero/Desktop/test/android-sdk-qairt/qairt/2.51.0.260929}"
NDK_HOME="${NDK_HOME:-/home/xero/Android/Sdk/ndk/29.0.14206865}"
STRIP="$NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/bin/llvm-strip"
JNILIBS="$STUDIO_DIR/src-tauri/gen/android/app/src/main/jniLibs/arm64-v8a"

export JAVA_HOME="${JAVA_HOME:-/usr/lib/jvm/java-17-temurin-jdk}"
export ANDROID_HOME="${ANDROID_HOME:-/home/xero/Android/Sdk}"
export NDK_HOME
export PATH="$HOME/.cargo/bin:$JAVA_HOME/bin:$ANDROID_HOME/platform-tools:$PATH"

mkdir -p "$JNILIBS"

echo "[1/3] Staging stripped ARM64 ESE engine & llama-server..."
cp "$BUILD_ARM64/ggml/src/libggml.so" "$JNILIBS/libggml.so"
cp "$BUILD_ARM64/src/libllama.so" "$JNILIBS/libllama.so"
cp "$BUILD_ARM64/examples/mtmd/libmtmd.so" "$JNILIBS/libmtmd.so"
cp "$BUILD_ARM64/bin/llama-server" "$JNILIBS/libllama_server.so"
cp "$NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/sysroot/usr/lib/aarch64-linux-android/libc++_shared.so" "$JNILIBS/libc++_shared.so"
"$STRIP" --strip-unneeded "$JNILIBS/libggml.so" "$JNILIBS/libllama.so" "$JNILIBS/libmtmd.so" "$JNILIBS/libllama_server.so"

if [ -d "$QAIRT_ROOT/lib/aarch64-android" ]; then
  echo "[2/3] Staging Qualcomm QNN Hexagon v79 HTP libraries..."
  for f in libQnnHtp.so libQnnHtpV79Stub.so libQnnHtpV79CalculatorStub.so libQnnHtpPrepare.so libQnnSystem.so; do
    if [ -f "$QAIRT_ROOT/lib/aarch64-android/$f" ]; then
      cp "$QAIRT_ROOT/lib/aarch64-android/$f" "$JNILIBS/$f"
    fi
  done
  if [ -f "$QAIRT_ROOT/lib/hexagon-v79/unsigned/libQnnHtpV79Skel.so" ]; then
    cp "$QAIRT_ROOT/lib/hexagon-v79/unsigned/libQnnHtpV79Skel.so" "$JNILIBS/libQnnHtpV79Skel.so"
  fi
fi

echo "[2.5/3] Syncing ESE Studio Android launcher icons..."
RES_DIR="$STUDIO_DIR/src-tauri/gen/android/app/src/main/res"
ICONS_ANDROID="$STUDIO_DIR/src-tauri/icons/android"
if [ -d "$ICONS_ANDROID" ]; then
  rm -f "$RES_DIR/drawable/ic_launcher_background.xml" "$RES_DIR/drawable-v24/ic_launcher_foreground.xml"
  cp -r "$ICONS_ANDROID"/mipmap-* "$RES_DIR/"
  mkdir -p "$RES_DIR/values"
  cat > "$RES_DIR/values/ic_launcher_background.xml" <<'XML'
<?xml version="1.0" encoding="utf-8"?>
<resources>
  <color name="ic_launcher_background">#1D1E20</color>
</resources>
XML
fi

echo "[3/3] Building ESE Studio Android APK (aarch64)..."
cd "$STUDIO_DIR"
npx tauri android build --apk --debug --target aarch64 --config src-tauri/tauri.android.conf.json
