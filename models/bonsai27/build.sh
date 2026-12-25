#!/bin/sh
# build bonsai_npu (engine + chat page), bnv_enc (picture encoder, CPU) and guard.
# LLAMA_DIR = a static llama.cpp build with the turbo-quant KV types (we use AtomicBot-ai/atomic-llama-cpp-turboquant), build/ inside:
# Apply llama/patches/turbo3-cpu-fast.patch of this repository there first (git apply): it makes the picture encoder about twice as fast. Then:
#   cmake -B build -DBUILD_SHARED_LIBS=OFF -DCMAKE_BUILD_TYPE=Release && cmake --build build -j4 --target llama mtmd
set -e; cd "$(dirname "$0")"; LT=$(cd "${LLAMA_DIR:?set LLAMA_DIR to your built llama.cpp (turboquant) tree}" && pwd); J=../../apps/agentc
CC=${CC:-clang}; CXX=${CXX:-clang++}; O=$(mktemp -d); trap 'rm -rf "$O"' EXIT; I="-I$LT/include -I$LT/ggml/include -I$J -I."
G="$LT/build/ggml/src/libggml.a $LT/build/ggml/src/libggml-cpu.a $LT/build/ggml/src/libggml-base.a"
$CC -O3 -mcpu=native -fopenmp -Wall -Wno-unused-function -DWEBUI="\"$PWD/webui.html\"" $I -c bonsai_npu.c -o $O/bonsai_npu.o
$CC -O2 -c santafe_stub.c -o $O/santafe_stub.o
$CC -O2 -c $J/cJSON.c -o $O/cjson.o
$CC -O3 -mcpu=native -fopenmp -Wall $I -c dspark.c -o $O/dspark.o
$CC -O3 -mcpu=native -c $LT/ggml/src/ggml-turbo-quant.c -I$LT/ggml/src -I$LT/ggml/include -o $O/turbo_quant.o   # turbo3 row kernels
$CXX -O2 -fopenmp $O/bonsai_npu.o $O/dspark.o $O/cjson.o $O/santafe_stub.o $O/turbo_quant.o -o bonsai_npu $LT/build/src/libllama.a $G -lm -ldl
$CC -O2 -Wall guard.c -o guard
if [ -f "$LT/build/tools/mtmd/libmtmd.a" ]; then
  $CXX -std=c++17 -O3 -mcpu=native -fopenmp -static-openmp -Wall $I -I$LT/tools/mtmd -I$LT/vendor bnv_enc.cpp $O/santafe_stub.o -o bnv_enc $LT/build/tools/mtmd/libmtmd.a $LT/build/src/libllama.a $G -lm -ldl -llog
else rm -f bnv_enc; echo "no libmtmd.a in $LT/build: built without pictures (cmake --build build --target mtmd adds them)"; fi
ls -la bonsai_npu guard bnv_enc 2>/dev/null || true
