#!/data/data/com.termux/files/usr/bin/bash
# build_p0.sh OUT.bin: the control-core half of the JIT, once for all models (LM=1: the variant that is a whole language model for LiteRT-LM, see jit_p0.c): the shell (start-up code) of the compiled exprot_m16, our loop (jit_p0.c) in its gap, and behind it the simple steps (kernels/graph/ops_graph.c, up to 32 KB). No Python.
set -euo pipefail; H="$(cd "$(dirname "$0")" && pwd)"; T="$H/../exprot_m16"; W="$(mktemp -d)"; trap 'rm -rf "$W"' EXIT; clang -O2 -w -o "$W/splice" "$H/../expert/splice_p0.c"; eval "$("$W/splice" inspect "$T/p0.bin")"
C="clang --target=riscv64-unknown-elf -mabi=lp64f -mno-relax -mcmodel=medany -O2 -ffreestanding -fno-builtin -fno-math-errno -fno-stack-protector -fno-pic -fno-jump-tables"
$C -march=rv64imafc_zicntr ${LM:+-DG6_LM} -c "$H/jit_p0.c" -o "$W/o.o"; $C -march=rv64imafc_zve32f_zvfhmin_zfhmin_zicntr -c "$H/../graph/ops_graph.c" -o "$W/g.o"
cat > "$W/ld" <<L
ENTRY(_start)
PROVIDE(dcache_flush_sym = $FLUSH); PROVIDE(flush = $FLUSH); PROVIDE(send_chunk_sym = $SEND_CHUNK); PROVIDE(finish_sym = $FINISH); PROVIDE(sync_sym = $SYNC); PROVIDE(ret_sym = $RET);
SECTIONS { . = $CAVE; .loop : { "$W/o.o"(.text.entry) "$W/o.o"(.text* .rodata* .srodata*) } . = 0x36000; .steps : { *(.text*) *(.rodata*) *(.srodata*) } .bad : { *(.data*) *(.sdata*) *(.bss*) *(.sbss*) *(.got*) } /DISCARD/ : { *(.eh_frame*) *(.comment*) *(.riscv.attributes*) }
ASSERT(SIZEOF(.bad) == 0, "control-core code must not have variables") }
L
ld.lld -T "$W/ld" -o "$W/elf" "$W/o.o" "$W/g.o"; for p in loop steps; do llvm-objcopy -O binary -j .$p "$W/elf" "$W/$p"; done
n=$(stat -c%s "$W/loop"); [ "$n" -le "$ROOM" ] || { echo "control-core loop too big: $n of $ROOM bytes"; exit 1; }; "$W/splice" patch "$T/p0.bin" "$W/out" "$CAVE" "$W/loop" "$HOOK"; "$W/splice" extend "$W/out" "$1" "$W/steps"; echo "control-core loop: $n of $ROOM bytes, simple steps: $(stat -c%s "$W/steps") of 32768 bytes"
