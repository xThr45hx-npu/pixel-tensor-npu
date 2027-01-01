#!/data/data/com.termux/files/usr/bin/bash
# run.sh OUT_DIR SECONDS CMD...: starts the worker as root, runs CMD with the plug-in, stops the worker. OUT_DIR: from build.sh. The worker's messages: OUT_DIR/run/worker.log
O="$(cd "$1" && pwd)"; S=$2; shift 2; H="$(cd "$(dirname "$0")" && pwd)"; K="$(cd "$H/../../kernels/exprot_m16" && pwd)"; R="$O/run"; mkdir -p "$R" "$O/cache"; chmod 700 "$R" "$O/cache"; : > "$R/worker.log"
export G6_PJRT_SOCKET="$R/worker.sock" PJRT_NAMES_AND_LIBRARY_PATHS="g6:$O/libtpu_g6_arm64.so"
su 0 -c "G6_GRAPH_SHELL='$K' G6_GRAPH_P0='$O/p0.bin' G6_PJRT_CACHE='${G6_PJRT_CACHE-$O/cache}' ${G6_PJRT_CACHE_MB:+G6_PJRT_CACHE_MB=$G6_PJRT_CACHE_MB} G6_PJRT_PYTHON='${G6_PJRT_PYTHON:-}' G6_PJRT_PYTHONPATH='${G6_PJRT_PYTHONPATH:-}' ${G6_GRAPH_BITS:+G6_GRAPH_BITS=$G6_GRAPH_BITS} TMPDIR=/data/local/tmp LD_LIBRARY_PATH=/vendor/lib64:/system/lib64 timeout $S '$O/g6_worker' '$R' '$R/worker.sock' '$H/export/read.sh' 1" >> "$R/worker.log" 2>&1 & W=$!
for i in $(seq 100); do [ -S "$R/worker.sock" ] && break; jobs -rp | grep -qx $W || { echo "the worker did not start:"; cat "$R/worker.log"; exit 1; }; sleep .1; done
timeout $((S-3)) "$@"; E=$?; for i in $(seq 30); do jobs -rp | grep -qx $W || break; sleep .1; done; su 0 -c "pkill -f '^$O/g6_worker'; chown -R $(id -u):$(id -g) '$R' '$O/cache'" 2>/dev/null; wait $W 2>/dev/null; exit $E
