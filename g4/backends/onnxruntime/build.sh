#!/bin/sh
# build.sh : libort_npu_g4.so and run_onnx. ORT_INC / ORT_LIB: where onnxruntime_c_api.h and libonnxruntime.so are (default: Termux's package onnxruntime)
set -e; cd "$(dirname "$0")"; P=${PREFIX:-/usr}; I=${ORT_INC:-$P/include/onnxruntime}; L=${ORT_LIB:-$P/lib}
${CC:-clang} -O2 -Wall -Wextra -shared -fPIC -fvisibility=hidden -I../common -I../../include -I$I -Wl,--no-undefined -o libort_npu_g4.so ort_npu_g4.c ../common/g4_program.c ../common/g4_matmul.c ../../src/npu_g4.c -ldl -lm
${CC:-clang} -O2 -Wall -Wextra -I$I -o run_onnx run_onnx.c -L$L -lonnxruntime -Wl,-rpath,$L
