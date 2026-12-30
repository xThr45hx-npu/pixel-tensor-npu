#!/data/data/com.termux/files/usr/bin/bash
# build.sh FREETPU_DIR OUT_DIR: OUT_DIR/p0.bin (the loop on the NPU's control core) and OUT_DIR/libg6graph.so. FREETPU_DIR: a clone of github.com/freesilicon/freetpu (packet encoders, Apache-2.0). No Python, no compiler of Google's.
set -euo pipefail; F="$(cd "$1/freetile" && pwd)"; mkdir -p "$2"; O="$(cd "$2" && pwd)"; cd "$(dirname "$0")/../.."; W="$(mktemp -d)"; trap 'rm -rf "$W"' EXIT
bash kernels/jit/build_p0.sh "$O/p0.bin"
for f in backends/pytorch/g6_graph.c common/json.c core/src/npu_g6.c; do clang -O2 -fPIC -w -Icore/include -c "$f" -o "$W/$(basename "$f").o" & done
for f in kernels/jit/g6_jit.cpp "$F/src/edgetpu_gemm_packets.cpp" "$F/src/edgetpu_packets.cpp" "$F/src/buenos_splines.cpp"; do clang++ -O2 -fPIC -std=c++20 -w -Ikernels/jit -Ikernels/expert -I"$F/include" -c "$f" -o "$W/$(basename "$f").o" & done; wait; [ "$(ls "$W"/*.o | wc -l)" = 7 ] || { echo "a file did not compile"; exit 1; }
clang++ -shared -o "$O/libg6graph.so" "$W"/*.o -ldl -lm
