# patch_tile4.py <src sp dir> <dst dir>: int4 FMA tile program + tile4_cave.s (TEST/BUILD TOOL, not shipped).
# Finds the 2-input main frame by its code (addi a4,sp,0x50; addi a7,sp,0x58; sd a0,0x10(sp); sd s3,0x38(sp); jal fill; jal sync),
# so programs whose frame moved (1024x1024 M=64: hook 0xa0ae instead of 0xa096) patch the same way. resume = hook + 0x10.
# The cave goes 16 B past the start of the first long zero run in [0x17000, 0x18000) (16-aligned; same spot as the hand-placed
# 0x17220 for the 2048 programs) and is assembled for that address (clang + ld.lld).
import sys, shutil, os, subprocess, tempfile
src, dst = sys.argv[1], sys.argv[2]; os.makedirs(dst, exist_ok=True)
ASM = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../kernels/tile4_loop/tile4_cave.s")
p0 = bytearray(open(f'{src}/p0.bin', 'rb').read())

def jal_target(pc, w):
    if w & 0x7f != 0x6f: return None
    imm = ((w >> 31) & 1) << 20 | ((w >> 12) & 0xff) << 12 | ((w >> 20) & 1) << 11 | ((w >> 21) & 0x3ff) << 1
    return pc + (imm - (1 << 21) if imm & (1 << 20) else imm)

pat = bytes.fromhex('9808' '93088105' '2ae8' '4efc'); hits = []; i = p0.find(pat)
while i >= 0: hits.append(i + 2); i = p0.find(pat, i + 1)
assert len(hits) == 1, f"hook pattern hits {[hex(h) for h in hits]}"
HOOK = hits[0]; RESUME = HOOK + 0x10
FILL = jal_target(HOOK + 8, int.from_bytes(p0[HOOK + 8:HOOK + 12], 'little'))
SYNC = jal_target(HOOK + 12, int.from_bytes(p0[HOOK + 12:HOOK + 16], 'little'))
assert FILL and SYNC, "fill/sync jal not found after the hook"

need = 256; CAVE = None; z = 0        # 16 B margin after the run start (a data word's trailing zeros are not padding)
for a in range(0x17000, 0x18000):
    z = z + 1 if p0[a] == 0 else 0
    if z >= need + 32:
        s = (a - z + 1 + 16 + 15) & ~15
        if a + 1 - s >= need: CAVE = s; break
assert CAVE is not None, "no zero run for the cave"

with tempfile.TemporaryDirectory() as t:
    run = lambda *c: subprocess.run(c, check=True)
    run("clang", "--target=riscv64-unknown-elf", "-march=rv64g", "-mno-relax", "-c", ASM, "-o", f"{t}/c.o")
    run("ld.lld", "-m", "elf64lriscv", f"-Ttext={CAVE:#x}", "--defsym", f"fill={FILL:#x}", "--defsym", f"sync={SYNC:#x}",
        "--defsym", f"resume={RESUME:#x}", "-e", "_start", f"{t}/c.o", "-o", f"{t}/c.elf")
    run("llvm-objcopy", "-O", "binary", "-j", ".text", f"{t}/c.elf", f"{t}/c.bin")
    cave = open(f"{t}/c.bin", "rb").read()
assert all(c == 0 for c in p0[CAVE:CAVE + len(cave)]) and CAVE + len(cave) <= 0x18000

off = CAVE - HOOK; imm = ((off >> 20) & 1) << 31 | ((off >> 1) & 0x3ff) << 21 | ((off >> 11) & 1) << 20 | ((off >> 12) & 0xff) << 12
p0[HOOK:HOOK + 4] = (imm | 0x6f).to_bytes(4, 'little'); p0[CAVE:CAVE + len(cave)] = cave
for f in ('desc.bin', 'p2.bin'): shutil.copy(f'{src}/{f}', f'{dst}/{f}')
open(f'{dst}/p0.bin', 'wb').write(p0)
print(f"patched {dst}: hook {HOOK:#x} resume {RESUME:#x} fill {FILL:#x} sync {SYNC:#x} cave {CAVE:#x} ({len(cave)} B)")
