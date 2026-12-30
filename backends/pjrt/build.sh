#!/data/data/com.termux/files/usr/bin/bash
# build.sh FREETPU_DIR OUT_DIR: OUT_DIR/libtpu_g6_arm64.so (the plug-in), g6_worker, libg6graph.so and p0.bin (our JIT). FREETPU_DIR: a clone of github.com/freesilicon/freetpu.
# The plug-in is loaded by a glibc Python, so it needs glibc's headers and libc.so.6: GLIBC (default Termux's glibc package). X86_LIBC=.../libc.so.6 also builds the x86 one, for PyTorch under FEX.
set -euo pipefail; F="$(cd "$1" && pwd)"; mkdir -p "$2"; O="$(cd "$2" && pwd)"; cd "$(dirname "$0")"; G="${GLIBC:-$PREFIX/glibc}"; I="$(clang -print-resource-dir)/include"
W=(-std=gnu11 -O2 -fPIC -shared -Wall -Wextra -nostdinc -isystem "$I" -isystem "$G/include" -Iinc -Isrc src/pjrt_g6.c -nostdlib -fuse-ld=lld -Wl,-soname,libtpu.so)
clang --target=aarch64-linux-gnu "${W[@]}" "$G/lib/libc.so.6" -o "$O/libtpu_g6_arm64.so"
[ -z "${X86_LIBC:-}" ] || clang --target=x86_64-linux-gnu "${W[@]}" "$X86_LIBC" -o "$O/libtpu_g6_x86.so"
bash ../pytorch/build.sh "$F" "$O"
clang -std=gnu11 -O2 -Wall -I../../core/include -Isrc src/g6_worker.c src/shlo2g.c -o "$O/g6_worker" -L"$O" -lg6graph -Wl,-rpath,"$O" -ldl -lm
