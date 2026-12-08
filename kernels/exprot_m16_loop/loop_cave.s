  .text
  .globl _start
# exprot_m16 (SDK v2.1 rotated LFM2-MoE expert, M=16) DIVE p0 loop cave; hook at 0xa1a2 jumps here (main frame:
# s0=ctx, s1=input, s2=output, sp+0x40 = p1 slot holding the parameter base).
# Control block at input+0x20000: int32 idx[16], +0x40 n (passes, >=1), +0x44 xs (input stride), +0x48 os (output stride).
# Pass k: p1 = base + idx[k]*0x553000, x = input + k*xs, out = output + k*os; then the original fill (0x9bc8) + sync (0x95c4).
_start:
  ld    t0, 0x40(sp)
  sd    t0, 0x28(sp)
  li    s3, 0
loop:
  lui   t2, 0x20
  add   t2, t2, s1
  slli  t1, s3, 2
  add   t1, t1, t2
  lw    t1, 0(t1)
  lui   t0, 0x553
  mul   t1, t1, t0
  ld    t0, 0x28(sp)
  add   t0, t0, t1
  sd    t0, 0x40(sp)
  lwu   t1, 0x48(t2)
  mul   t1, t1, s3
  add   t1, t1, s2
  sd    t1, 0x38(sp)
  lwu   t1, 0x44(t2)
  mul   t1, t1, s3
  add   t1, t1, s1
  sd    t1, 0x30(sp)
  sd    s0, 0x20(sp)
  addi  a1, sp, 0x30
  addi  a4, sp, 0x38
  addi  a7, sp, 0x40
  call  fill
  call  sync
  addi  s3, s3, 1
  lui   t2, 0x20
  add   t2, t2, s1
  lw    t1, 0x40(t2)
  blt   s3, t1, loop
  sd    s2, 0x38(sp)
  sd    s1, 0x30(sp)
  tail  resume
