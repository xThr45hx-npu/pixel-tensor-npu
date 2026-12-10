  .text
  .globl _start
# Command list on the NPU control core (chaining): tile grids (type 0) + glue ops in C (type != 0: ops_v.c ops_run(rec, in0, out)).
# Several int4 FMA tile grids in ONE NPU call; a grid can read an earlier one's
# output. Same hook/frame as tile4_cave.s (x 0x48 / acc 0x50 / out 0x58 / p1 0x60, &p1 at sp+0x10, ctx sp+0x38); only t-regs and
# s3 are used, so fill/sync clobbering a-regs cannot break the loop state.
# Control block at in0 (s0): u32 S at +0; stage i record at +0x40 + 0x40*i (offsets relative to the selected buffer; out = s2):
#  +0 Q, +4 P, +8 ws, +12 xsel (0 = in0, 1 = out), +16 xoff, +20 xs, +24 asel, +28 aoff, +32 aqs, +36 ooff, +40 os, +44 ppoff, +48 pps,
#  +60 type (0 = tile grid; else an op record with Q = P = 1, ws = 0, run by ops_run)
# Global pass t -> stage i, local u; p = u % P, q = u / P.
#  x   = sel(xsel) + xoff + p*xs
#  acc = p == 0 ? sel(asel) + aoff + q*aqs : out + ppoff + ((p-1)&1)*pps
#  out = p == P-1 ? out + ooff + q*os : out + ppoff + (p&1)*pps
# p1 slot += ws after every pass: all stages' tiles back to back in one weight buffer, in pass order.
  .macro FIND                 # s3 = global pass -> t4 = stage record, t5 = local pass, t3 = 0 if past the last stage
  lwu   t3, 0(s0)
  addi  t4, s0, 0x40
  mv    t5, s3
1:
  beqz  t3, 2f
  lwu   t0, 0(t4)
  lwu   t1, 4(t4)
  mul   t2, t0, t1
  bltu  t5, t2, 2f
  sub   t5, t5, t2
  addi  t4, t4, 0x40
  addi  t3, t3, -1
  j     1b
2:
  .endm
_start:
  sd    s3, 0x38(sp)
  addi  t0, sp, 0x60
  sd    t0, 0x10(sp)
  li    s3, 0
loop:
  FIND
  beqz  t3, done
  lwu   t0, 60(t4)
  beqz  t0, 10f
  mv    a0, t4
  mv    a1, s0
  mv    a2, s2
  call  ops_run
  j     11f
10:
  lwu   t1, 4(t4)
  remu  t3, t5, t1
  divu  t5, t5, t1
  lwu   t0, 12(t4)
  lwu   t2, 16(t4)
  lwu   t6, 20(t4)
  mul   t6, t6, t3
  add   t6, t6, t2
  beqz  t0, 3f
  add   t6, t6, s2
  j     9f
3:
  add   t6, t6, s0
9:
  sd    t6, 0x48(sp)
  bnez  t3, 4f
  lwu   t0, 24(t4)
  lwu   t2, 28(t4)
  lwu   t6, 32(t4)
  mul   t6, t6, t5
  add   t6, t6, t2
  beqz  t0, 5f
  add   t6, t6, s2
  j     6f
5:
  add   t6, t6, s0
  j     6f
4:
  addi  t6, t3, -1
  andi  t6, t6, 1
  lwu   t2, 48(t4)
  mul   t6, t6, t2
  lwu   t2, 44(t4)
  add   t6, t6, t2
  add   t6, t6, s2
6:
  sd    t6, 0x50(sp)
  addi  t0, t1, -1
  bne   t3, t0, 7f
  lwu   t2, 36(t4)
  lwu   t6, 40(t4)
  mul   t6, t6, t5
  add   t6, t6, t2
  add   t6, t6, s2
  j     8f
7:
  andi  t6, t3, 1
  lwu   t2, 48(t4)
  mul   t6, t6, t2
  lwu   t2, 44(t4)
  add   t6, t6, t2
  add   t6, t6, s2
8:
  sd    t6, 0x58(sp)
  addi  a0, sp, 0x60
  addi  a1, sp, 0x48
  addi  a4, sp, 0x50
  addi  a7, sp, 0x58
  call  fill
  call  sync
11:
  FIND
  lwu   t1, 8(t4)
  ld    t0, 0x60(sp)
  add   t0, t0, t1
  sd    t0, 0x60(sp)
  addi  s3, s3, 1
  j     loop
done:
  tail  resume
