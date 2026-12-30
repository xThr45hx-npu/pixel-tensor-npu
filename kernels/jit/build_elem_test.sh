#!/data/data/com.termux/files/usr/bin/bash
# TEST ONLY. build_elem_test.sh FREETPU_DIR OUT_DIR: OUT_DIR/{mul,silu,swiglu}, check with tests/jit_elem_test.c OUT_DIR. No Python, no compiler of Google's; the shell of the program comes from kernels/exprot_m16.
set -euo pipefail; H="$(cd "$(dirname "$0")" && pwd)"; E="$H/../expert"; T="$H/../exprot_m16"; F="$1/freetile"; O="$2"; mkdir -p "$O"; W="$(mktemp -d)"; trap 'rm -rf "$W"' EXIT
clang++ -O2 -std=c++20 -w -I"$H" -I"$E" -I"$F/include" -o "$W/mk" "$H/mk_elem_test.cpp" "$F/src/edgetpu_gemm_packets.cpp" "$F/src/edgetpu_packets.cpp" "$F/src/buenos_splines.cpp"; clang -O2 -w -o "$W/splice" "$E/splice_p0.c"; eval "$("$W/splice" inspect "$T/p0.bin")"
clang --target=riscv64-unknown-elf -mabi=lp64f -march=rv64imafc_zicntr -mno-relax -mcmodel=medany -O2 -ffreestanding -fno-builtin -fno-stack-protector -fno-pic -fno-jump-tables -c "$H/elem_test_p0.c" -o "$W/o.o"
cat > "$W/ld" <<L
ENTRY(_start)
PROVIDE(dcache_flush_sym = $FLUSH); PROVIDE(send_chunk_sym = $SEND_CHUNK); PROVIDE(finish_sym = $FINISH); PROVIDE(sync_sym = $SYNC); PROVIDE(ret_sym = $RET);
SECTIONS { . = $CAVE; .text : { *(.text.entry) *(.text*) *(.rodata*) *(.srodata*) } /DISCARD/ : { *(.eh_frame*) *(.comment*) *(.riscv.attributes*) } }
L
ld.lld -T "$W/ld" -o "$W/elf" "$W/o.o"; llvm-objcopy -O binary "$W/elf" "$W/bin"; for k in mul silu swiglu; do "$W/mk" "$T" "$O/$k" $k; "$W/splice" patch "$T/p0.bin" "$O/$k/p0.bin" "$CAVE" "$W/bin" "$HOOK"; done
