#!/bin/sh
# build libnpu_g4 (static + shared) and tools. Works on the G4 (Termux clang) or the G6 for host-only tools.
set -e; cd "$(dirname "$0")"; mkdir -p out
CC=${CC:-clang}; CF="-O2 -Wall -Wextra -Iinclude"
$CC $CF -fPIC -c src/npu_g4.c -o out/npu_g4.o
ar rcs out/libnpu_g4.a out/npu_g4.o
$CC -shared -o out/libnpu_g4.so out/npu_g4.o -lm
$CC $CF -o out/g4run tools/g4run.c out/libnpu_g4.a -lm
$CC $CF -Wno-deprecated-declarations -o out/g4desc tools/g4desc.c out/libnpu_g4.a -lm
rm -f out/npu_g4.o
echo built: out/libnpu_g4.a out/libnpu_g4.so out/g4run out/g4desc
