#!/data/data/com.termux/files/usr/bin/bash
# torch_tpu.sh OUT_DIR PACKAGES SECONDS PYTHON_ARGS...: runs a script with ARM PyTorch and torch_tpu, no FEX. OUT_DIR: from build.sh. PACKAGES: folder with torch and torch_tpu for the glibc Python 3.12.
# export/ comes first in PYTHONPATH: its libtpu folder stands in for Google's package. The script starts with "import g6tpu".
O="$(cd "$1" && pwd)"; P="$(cd "$2" && pwd)"; S=$3; shift 3; H="$(cd "$(dirname "$0")" && pwd)"
export G6_PJRT_PYTHON="${G6_PJRT_PYTHON:-$PREFIX/glibc/bin/python3.12}"
exec bash "$H/run.sh" "$O" "$S" env -u LD_PRELOAD OPENBLAS_CORETYPE=ARMV8 PYTHONPATH="$H/export:$P" PYTHONUNBUFFERED=1 G6_PJRT_LIB="$O/libtpu_g6_arm64.so" PJRT_DEVICE=TPU TPU_SKIP_MDS_QUERY=1 \
  TPU_WORKER_HOSTNAMES=localhost TPU_WORKER_ID=0 TPU_CHIPS_PER_HOST_BOUNDS=1,1,1 TPU_HOST_BOUNDS=1,1,1 TPU_VISIBLE_DEVICE_PATHS="${TPU_VISIBLE_DEVICE_PATHS:-/dev/edgetpu}" "$PREFIX/glibc/bin/python3.12" "$@"
