  .text
  .globl _start
# Tile-grid loop with on-NPU accumulation for the int4 FMA tile y = FC(x, w) + acc (SDK v2.1, 2 inputs / 1 output).
# Hook: `addi a7,sp,0x58` -> j _start. Main frame at the hook: s0 = input0 (x), s1 = input1 (acc), s2 = output, s3 = ctx;
# slots sp+0x48 x, 0x50 acc, 0x58 out, 0x60 p1 (weight base); fill takes &p1 as a stack arg at sp+0x10 and ctx at sp+0x38.
# Control block at x+0: u32 Q, P, ws (tile p1 bytes), xs (x block stride), os (block stride), zoff (zero block, in x),
# ppoff (2 ping-pong blocks, in the output). x blocks from x+0x1000. Pass t = q*P + p: x = x+0x1000 + p*xs;
# acc = p == 0 ? x+zoff : out+ppoff+((p-1)&1)*os; out = p == P-1 ? out+q*os : out+ppoff+(p&1)*os; p1 slot += ws per pass.
_start:
  sd    s3, 0x38(sp)
  addi  t0, sp, 0x60
  sd    t0, 0x10(sp)
  li    s3, 0
loop:
  lwu   t2, 4(s0)
  remu  t3, s3, t2
  divu  t4, s3, t2
  lwu   t1, 12(s0)
  mul   t1, t1, t3
  add   t1, t1, s0
  lui   t0, 1
  add   t1, t1, t0
  sd    t1, 0x48(sp)
  lwu   t5, 16(s0)
  lwu   t6, 24(s0)
  add   t6, t6, s2
  bnez  t3, 1f
  lwu   t1, 20(s0)
  add   t1, t1, s0
  j     2f
1:
  addi  t1, t3, -1
  andi  t1, t1, 1
  mul   t1, t1, t5
  add   t1, t1, t6
2:
  sd    t1, 0x50(sp)
  addi  t0, t2, -1
  bne   t3, t0, 3f
  mul   t1, t4, t5
  add   t1, t1, s2
  j     4f
3:
  andi  t1, t3, 1
  mul   t1, t1, t5
  add   t1, t1, t6
4:
  sd    t1, 0x58(sp)
  addi  a0, sp, 0x60
  addi  a1, sp, 0x48
  addi  a4, sp, 0x50
  addi  a7, sp, 0x58
  call  fill
  call  sync
  ld    t0, 0x60(sp)
  lwu   t1, 8(s0)
  add   t0, t0, t1
  sd    t0, 0x60(sp)
  addi  s3, s3, 1
  lwu   t1, 0(s0)
  lwu   t2, 4(s0)
  mul   t1, t1, t2
  blt   s3, t1, loop
  tail  resume
