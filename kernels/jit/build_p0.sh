#!/data/data/com.termux/files/usr/bin/bash
# build_p0.sh OUT.bin: the control-core half of the JIT, once for all models. The shell (start-up code) comes from the compiled exprot_m16. No Python.
set -euo pipefail; H="$(cd "$(dirname "$0")" && pwd)"; T="$H/../exprot_m16"; W="$(mktemp -d)"; trap 'rm -rf "$W"' EXIT; clang -O2 -w -o "$W/splice" "$H/../expert/splice_p0.c"; eval "$("$W/splice" inspect "$T/p0.bin")"
C="clang --target=riscv64-unknown-elf -mabi=lp64f -mno-relax -mcmodel=medany -O2 -ffreestanding -fno-builtin -fno-math-errno -fno-stack-protector -fno-pic -fno-jump-tables"
$C -march=rv64imafc_zicntr -c "$H/jit_p0.c" -o "$W/o.o"; $C -march=rv64imafc_zve32f_zicntr -c "$H/../graph/ops_graph.c" -o "$W/g.o"
cat > "$W/ld" <<L
ENTRY(_start)
PROVIDE(dcache_flush_sym = $FLUSH); PROVIDE(flush = $FLUSH); PROVIDE(send_chunk_sym = $SEND_CHUNK); PROVIDE(finish_sym = $FINISH); PROVIDE(sync_sym = $SYNC); PROVIDE(ret_sym = $RET);
SECTIONS { . = $CAVE; .text : { *(.text.entry) *(.text*) *(.rodata*) *(.srodata*) } /DISCARD/ : { *(.eh_frame*) *(.comment*) *(.riscv.attributes*) } }
L
ld.lld -T "$W/ld" -o "$W/elf" "$W/o.o" "$W/g.o"; llvm-objcopy -O binary "$W/elf" "$W/bin"; [ "$(stat -c%s "$W/bin")" -le "$ROOM" ] || { echo "control-core code too big: $(stat -c%s "$W/bin") of $ROOM bytes"; exit 1; }; "$W/splice" patch "$T/p0.bin" "$1" "$CAVE" "$W/bin" "$HOOK"; echo "control-core loop: $(stat -c%s "$W/bin") of $ROOM bytes"
