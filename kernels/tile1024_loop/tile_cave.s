  .text
  .globl _start
# Tile-grid loop for a 1024x1024 int8 FC template (SDK v2.1, 1 in / 1 out). Hook: `addi a7,sp,0x40` -> j _start.
# Main frame: s0 = ctx, s1 = input, s2 = output, sp+0x40 = p1 slot (weight base). Control block at input+0:
# u32 Q, P, ws (tile p1 bytes), xs (x block stride), os (output block stride); x blocks from input+0x1000.
# Pass t = 0..Q*P-1: p = t % P; p1 = base + t*ws; x = input + 0x1000 + p*xs; out = output + t*os; fill (0x9bc8) + sync (0x95c4).
_start:
  ld    t0, 0x40(sp)
  sd    t0, 0x28(sp)
  li    s3, 0
loop:
  lwu   t1, 8(s1)
  mul   t1, t1, s3
  ld    t0, 0x28(sp)
  add   t0, t0, t1
  sd    t0, 0x40(sp)
  lwu   t1, 16(s1)
  mul   t1, t1, s3
  add   t1, t1, s2
  sd    t1, 0x38(sp)
  lwu   t2, 4(s1)
  remu  t1, s3, t2
  lwu   t2, 12(s1)
  mul   t1, t1, t2
  add   t1, t1, s1
  lui   t2, 1
  add   t1, t1, t2
  sd    t1, 0x30(sp)
  sd    s0, 0x20(sp)
  addi  a1, sp, 0x30
  addi  a4, sp, 0x38
  addi  a7, sp, 0x40
  call  fill
  call  sync
  addi  s3, s3, 1
  lwu   t1, 0(s1)
  lwu   t2, 4(s1)
  mul   t1, t1, t2
  blt   s3, t1, loop
  sd    s2, 0x38(sp)
  sd    s1, 0x30(sp)
  tail  resume
