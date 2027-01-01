#!/data/data/com.termux/files/usr/bin/bash
# torch_xla.sh OUT_DIR PACKAGES SECONDS PYTHON_ARGS...: runs a script with ARM PyTorch 2.9 and torch_xla 2.9, no FEX. OUT_DIR: from build.sh. PACKAGES: folder with torch and torch_xla for the glibc Python 3.12.
O="$(cd "$1" && pwd)"; P="$(cd "$2" && pwd)"; S=$3; shift 3; H="$(cd "$(dirname "$0")" && pwd)"; export G6_PJRT_PYTHON="${G6_PJRT_PYTHON:-$PREFIX/glibc/bin/python3.12}"
exec bash "$H/run.sh" "$O" "$S" env -u LD_PRELOAD OPENBLAS_CORETYPE=ARMV8 PYTHONPATH="$P" PYTHONUNBUFFERED=1 G6_PJRT_LIB="$O/libtpu_g6_arm64.so" PJRT_DEVICE=LIBRARY PJRT_LIBRARY_PATH="$O/libtpu_g6_arm64.so" XLA_STABLEHLO_COMPILE=1 TPU_SKIP_MDS_QUERY=1 TPU_ACCELERATOR_TYPE=v6e-1 ACCELERATOR_TYPE=v6e-1 LD_LIBRARY_PATH="$PREFIX/glibc/lib" \
  "$PREFIX/glibc/bin/python3.12" "$@"
