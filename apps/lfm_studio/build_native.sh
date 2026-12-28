#!/usr/bin/env bash
# Builds models/lfm2_onecall/lfm_serve, unchanged, into the app. Needs the Android NDK (ANDROID_NDK_HOME).
# It is a program; the lib*.so name is what makes Android unpack it to a folder an app may start programs from.
set -e
cd "$(dirname "$0")"; R=../..; S=$R/models/lfm2_onecall; O=app/src/main/jniLibs/arm64-v8a
NDK=${ANDROID_NDK_HOME:?set ANDROID_NDK_HOME to the Android NDK}
CC=$(ls "$NDK"/toolchains/llvm/prebuilt/*/bin/aarch64-linux-android35-clang | head -1)
mkdir -p $O
"$CC" -O2 -Wall -fPIE -pie -Wl,-z,max-page-size=16384 -DWEBUI="\"$S/webui.html\"" \
  -Inative -I$S -I$R/core/include -I$R/apps/agentc -o $O/liblfm_serve.so \
  $S/lfm_serve.c $S/engine.c $S/chat.c $S/tok.c $S/pack24.c $R/apps/agentc/cJSON.c $R/core/src/npu_g6.c $R/core/src/npu_g6_pack.c -ldl -lm
ls -l $O/liblfm_serve.so
