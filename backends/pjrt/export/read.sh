#!/system/bin/sh
# starts read.py with a Python that has JAX: G6_PJRT_PYTHON (default python3), its packages in G6_PJRT_PYTHONPATH
export PYTHONPATH="$G6_PJRT_PYTHONPATH" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_CORETYPE=ARMV8; unset LD_PRELOAD LD_LIBRARY_PATH
exec "${G6_PJRT_PYTHON:-python3}" "${0%/*}/read.py"
