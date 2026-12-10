# patch_tile4cmd.py <src sp dir> <dst dir>: int4 FMA tile program + kernels/tile4_cmd (tile4_cmd.s + ops_v.c): command list with C glue ops.
# Same hook search as patch4.py; the cave (asm loop first, then the C ops and their constants) is linked as one blob into the
# longest zero run in [0x17000, 0x18000); flush = p0's cache helper found by its code bytes.
# The control core runs F but traps on D (fsd/fld -> firmware error 10, 2026-12-10): C is built rv64imafc / lp64f.
import sys, shutil, os, subprocess, tempfile
src, dst = sys.argv[1], sys.argv[2]; os.makedirs(dst, exist_ok=True); H = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../kernels/tile4_cmd")
p0 = bytearray(open(f'{src}/p0.bin', 'rb').read())
def jal_target(pc, w):
    if w & 0x7f != 0x6f: return None
    imm = ((w >> 31) & 1) << 20 | ((w >> 12) & 0xff) << 12 | ((w >> 20) & 1) << 11 | ((w >> 21) & 0x3ff) << 1
    return pc + (imm - (1 << 21) if imm & (1 << 20) else imm)
pat = bytes.fromhex('9808' '93088105' '2ae8' '4efc'); hits = []; i = p0.find(pat)
while i >= 0: hits.append(i + 2); i = p0.find(pat, i + 1)
assert len(hits) == 1, hits
HOOK = hits[0]; RESUME = HOOK + 0x10
FILL = jal_target(HOOK + 8, int.from_bytes(p0[HOOK + 8:HOOK + 12], 'little')); SYNC = jal_target(HOOK + 12, int.from_bytes(p0[HOOK + 12:HOOK + 16], 'little'))
fl = bytes.fromhex('37461010' '0f00f00f' 'aa95'); fh = []; i = p0.find(fl)
while i >= 0: fh.append(i); i = p0.find(fl, i + 1)
assert fh and all(p0[h:h + 0x80] == p0[fh[0]:fh[0] + 0x80] for h in fh), f"flush helper copies {fh}"   # identical copies (0x9098, 0x91a6)
FLUSH = fh[0]
best = (0, 0); z = 0
for a in range(0x17000, 0x18000):
    z = z + 1 if p0[a] == 0 else 0
    if z > best[0]: best = (z, a - z + 1)
CAVE = (best[1] + 16 + 15) & ~15; ROOM = best[1] + best[0] - CAVE
CF = ["clang", "--target=riscv64-unknown-elf", os.environ.get("OPS_ABI", "-mabi=lp64f"), "-mno-relax", "-mcmodel=medany", "-ffreestanding", "-fno-builtin",
      "-fno-math-errno", "-fno-stack-protector", "-fno-pic", "-O2"]
with tempfile.TemporaryDirectory() as t:
    run = lambda *c: subprocess.run(c, check=True)
    run(*CF, "-march=rv64g", "-c", f"{H}/tile4_cmd.s", "-o", f"{t}/a.o")
    run(*CF, os.environ.get("OPS_MARCH", "-march=rv64imafc_zve32f_zicntr"), *os.environ.get("OPS_DEFS", "").split(), "-c", f"{H}/" + os.environ.get("OPS_SRC", "ops_v.c"), "-o", f"{t}/o.o")
    open(f"{t}/l.ld", "w").write(f"SECTIONS {{ . = {CAVE:#x}; .text : {{ {t}/a.o(.text) *(.text*) *(.rodata*) *(.srodata*) }}\n"
        "  .bad : { *(.data*) *(.sdata*) *(.bss*) *(.sbss*) } /DISCARD/ : { *(.comment) *(.riscv.attributes) *(.note*) *(.eh_frame*) } }\n")
    run("ld.lld", "-m", "elf64lriscv", "-T", f"{t}/l.ld", "--defsym", f"fill={FILL:#x}", "--defsym", f"sync={SYNC:#x}",
        "--defsym", f"resume={RESUME:#x}", "--defsym", f"flush={FLUSH:#x}", "-e", "_start", f"{t}/a.o", f"{t}/o.o", "-o", f"{t}/c.elf")
    sz = subprocess.run(["llvm-size", "-A", f"{t}/c.elf"], capture_output=True, text=True).stdout
    assert not any(l.split()[0] == ".bad" and int(l.split()[1]) for l in sz.splitlines() if l.startswith(".bad")), "globals in ops.c"
    run("llvm-objcopy", "-O", "binary", "-j", ".text", f"{t}/c.elf", f"{t}/c.bin")
    cave = open(f"{t}/c.bin", "rb").read()
assert len(cave) + 16 <= ROOM, (len(cave), ROOM)
assert all(c == 0 for c in p0[CAVE:CAVE + len(cave)])
off = CAVE - HOOK; imm = ((off >> 20) & 1) << 31 | ((off >> 1) & 0x3ff) << 21 | ((off >> 11) & 1) << 20 | ((off >> 12) & 0xff) << 12
p0[HOOK:HOOK + 4] = (imm | 0x6f).to_bytes(4, 'little'); p0[CAVE:CAVE + len(cave)] = cave
for f in ('desc.bin', 'p2.bin'): shutil.copy(f'{src}/{f}', f'{dst}/{f}')
open(f'{dst}/p0.bin', 'wb').write(p0)
print(f"patched {dst}: hook {HOOK:#x} resume {RESUME:#x} fill {FILL:#x} sync {SYNC:#x} flush {FLUSH:#x} cave {CAVE:#x} ({len(cave)} of {ROOM} B)")
