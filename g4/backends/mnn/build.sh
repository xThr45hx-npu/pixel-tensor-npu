#!/bin/sh
# build.sh MNN_SOURCE MNN_LIB_DIR : libmnn_npu_g4.so and run_mnn. MNN built with -DMNN_WITH_PLUGIN=ON
set -e; M=$(cd "${1:?folder of the MNN source}" && pwd); L=$(cd "${2:?folder with libMNN.so}" && pwd); cd "$(dirname "$0")"
${CC:-clang} -O2 -Wall -Wextra -c -fPIC -fvisibility=hidden -I../common -I../../include ../common/g4_program.c ../../src/npu_g4.c
${CXX:-clang++} -std=c++17 -O2 -Wall -shared -fPIC -fvisibility=hidden -I../common -I$M/include -I$M/schema/current -I$M/3rd_party/flatbuffers/include -o libmnn_npu_g4.so mnn_npu_g4.cpp g4_program.o npu_g4.o -L$L -lMNN -ldl -lm -Wl,--no-undefined
${CXX:-clang++} -std=c++17 -O2 -Wall -I$M/include -o run_mnn run_mnn.cpp -L$L -lMNN -ldl -Wl,-rpath,$L
rm -f g4_program.o npu_g4.o
