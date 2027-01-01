#!/data/data/com.termux/files/usr/bin/bash
# run.sh OUT_DIR LLAMA_BIN_DIR PROGRAM ARGS...: one of llama.cpp's programs as root with the NPU backend, for example
#   run.sh ~/g6gg ~/llama.cpp/build/bin llama-server -m ~/model.gguf --port 8080
# OUT_DIR: from build.sh. Adds -dev G6GRAPH, so llama.cpp stops if the backend is missing and never goes on without the NPU.
set -euo pipefail; O="$(cd "$1" && pwd)"; B="$(cd "$2" && pwd)"; P="$3"; shift 3; q=""; for a in "$@"; do [ -e "$a" ] && a="$(realpath "$a")"; q="$q '${a//\'/\'\\\'\'}'"; done
exec su 0 -c "export HOME='$HOME' TMPDIR=/data/local/tmp LD_LIBRARY_PATH='$B:/vendor/lib64:/system/lib64:$PREFIX/lib' GGML_BACKEND_PATH='$O/libggml-g6graph.so' ${G6NPU_ALLOW_CPU:+G6NPU_ALLOW_CPU=$G6NPU_ALLOW_CPU} ${G6NPU_TIMES:+G6NPU_TIMES=$G6NPU_TIMES} ${G6_GRAPH_SPARE_MB:+G6_GRAPH_SPARE_MB=$G6_GRAPH_SPARE_MB} ${G6NPU_CHECK:+G6NPU_CHECK=$G6NPU_CHECK}; exec '$B/$P' -dev G6GRAPH $q"
