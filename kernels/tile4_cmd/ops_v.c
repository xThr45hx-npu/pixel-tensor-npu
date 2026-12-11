// ops_v.c — glue ops on the NPU control core (RVV, VLEN 512, f32 only: the core traps on D instructions), called by
// tile4_cmd.s between tile grids. Freestanding: no libc, no globals. DMA-written inputs are invalidated and results cleaned with
// p0's cache helper flush(addr, bytes) (line | 3<<56 -> MMIO 0x10104200; costs ~0 next to the math).
#include <riscv_vector.h>
typedef unsigned int u32; typedef unsigned long u64;
extern void flush(void *addr, u64 bytes);
struct rec { u32 Q, P, ws, xsel, xoff, xs, asel, aoff, aqs, ooff, os, ppoff, pps, a13, a14, type; };
static float *ptr(u32 sel, u32 off, char *in0, char *out) { return (float *)((sel ? out : in0) + off); }
// unnormalized 1024-point Walsh-Hadamard transform in place (scale and signs are folded into the caller's pass).
// Spans 1..8 pair columns of a 64 x 16 view: 16 rows at a time are loaded as 16 column vectors (two strided 8-field segment
// loads), the 4 stages run in registers, two segment stores. Spans >= 16: unit-stride butterflies.
#define BF(a, b) do { vfloat32m1_t t_ = a; a = __riscv_vfadd_vv_f32m1(a, b, 16); b = __riscv_vfsub_vv_f32m1(t_, b, 16); } while (0)
#define GA(t, i) __riscv_vget_v_f32m1x8_f32m1(t, i)
#define SA(t, i, v) t = __riscv_vset_v_f32m1_f32m1x8(t, i, v)
static void wht1024(float *x) {
  for (int r0 = 0; r0 < 64; r0 += 16) { float *p = x + r0 * 16;
    vfloat32m1x8_t A = __riscv_vlsseg8e32_v_f32m1x8(p, 64, 16), B = __riscv_vlsseg8e32_v_f32m1x8(p + 8, 64, 16);
    vfloat32m1_t c0 = GA(A, 0), c1 = GA(A, 1), c2 = GA(A, 2), c3 = GA(A, 3), c4 = GA(A, 4), c5 = GA(A, 5), c6 = GA(A, 6), c7 = GA(A, 7);
    vfloat32m1_t c8 = GA(B, 0), c9 = GA(B, 1), c10 = GA(B, 2), c11 = GA(B, 3), c12 = GA(B, 4), c13 = GA(B, 5), c14 = GA(B, 6), c15 = GA(B, 7);
    BF(c0, c1); BF(c2, c3); BF(c4, c5); BF(c6, c7); BF(c8, c9); BF(c10, c11); BF(c12, c13); BF(c14, c15);
    BF(c0, c2); BF(c1, c3); BF(c4, c6); BF(c5, c7); BF(c8, c10); BF(c9, c11); BF(c12, c14); BF(c13, c15);
    BF(c0, c4); BF(c1, c5); BF(c2, c6); BF(c3, c7); BF(c8, c12); BF(c9, c13); BF(c10, c14); BF(c11, c15);
    BF(c0, c8); BF(c1, c9); BF(c2, c10); BF(c3, c11); BF(c4, c12); BF(c5, c13); BF(c6, c14); BF(c7, c15);
    SA(A, 0, c0); SA(A, 1, c1); SA(A, 2, c2); SA(A, 3, c3); SA(A, 4, c4); SA(A, 5, c5); SA(A, 6, c6); SA(A, 7, c7);
    SA(B, 0, c8); SA(B, 1, c9); SA(B, 2, c10); SA(B, 3, c11); SA(B, 4, c12); SA(B, 5, c13); SA(B, 6, c14); SA(B, 7, c15);
    __riscv_vssseg8e32_v_f32m1x8(p, 64, A, 16); __riscv_vssseg8e32_v_f32m1x8(p + 8, 64, B, 16); }
  for (int h = 16; h < 1024; h <<= 1)
    for (int i = 0; i < 1024; i += 2 * h) for (int j = 0; j < h; ) { size_t vl = __riscv_vsetvl_e32m8(h - j);
      vfloat32m8_t a = __riscv_vle32_v_f32m8(x + i + j, vl), b = __riscv_vle32_v_f32m8(x + i + h + j, vl);
      __riscv_vse32_v_f32m8(x + i + j, __riscv_vfadd_vv_f32m8(a, b, vl), vl); __riscv_vse32_v_f32m8(x + i + h + j, __riscv_vfsub_vv_f32m8(a, b, vl), vl);
      j += (int)vl; }
}
// second half of a 2048-point WHT: butterfly across the two (already transformed) 1024 halves
static void cross1024(float *x) {
  for (int i = 0; i < 1024; ) { size_t vl = __riscv_vsetvl_e32m8(1024 - i);
    vfloat32m8_t a = __riscv_vle32_v_f32m8(x + i, vl), b = __riscv_vle32_v_f32m8(x + 1024 + i, vl);
    __riscv_vse32_v_f32m8(x + i, __riscv_vfadd_vv_f32m8(a, b, vl), vl); __riscv_vse32_v_f32m8(x + 1024 + i, __riscv_vfsub_vv_f32m8(a, b, vl), vl);
    i += (int)vl; }
}
static vfloat32m2_t vexp(vfloat32m2_t x, size_t vl) {   // expf, |rel err| ~1e-7 on [-87, 88]; below -87 -> ~0 (LMUL 2: no spills)
  x = __riscv_vfmax_vf_f32m2(__riscv_vfmin_vf_f32m2(x, 88.f, vl), -87.f, vl);
  vint32m2_t n = __riscv_vfcvt_x_f_v_i32m2(__riscv_vfmul_vf_f32m2(x, 1.44269504f, vl), vl);   // round to nearest
  vfloat32m2_t nf = __riscv_vfcvt_f_x_v_f32m2(n, vl);
  vfloat32m2_t r = __riscv_vfnmsac_vf_f32m2(__riscv_vfnmsac_vf_f32m2(x, 0.693145752f, nf, vl), 1.42860677e-6f, nf, vl);
  vfloat32m2_t p = __riscv_vfmv_v_f_f32m2(0.00138888892f, vl);
  p = __riscv_vfmadd_vv_f32m2(p, r, __riscv_vfmv_v_f_f32m2(0.00833333377f, vl), vl);
  p = __riscv_vfmadd_vv_f32m2(p, r, __riscv_vfmv_v_f_f32m2(0.0416666679f, vl), vl);
  p = __riscv_vfmadd_vv_f32m2(p, r, __riscv_vfmv_v_f_f32m2(0.166666672f, vl), vl);
  p = __riscv_vfmadd_vv_f32m2(p, r, __riscv_vfmv_v_f_f32m2(0.5f, vl), vl);
  p = __riscv_vfmadd_vv_f32m2(p, r, __riscv_vfmv_v_f_f32m2(1.f, vl), vl);
  p = __riscv_vfmadd_vv_f32m2(p, r, __riscv_vfmv_v_f_f32m2(1.f, vl), vl);
  vint32m2_t e = __riscv_vsll_vx_i32m2(__riscv_vadd_vx_i32m2(n, 127, vl), 23, vl);
  return __riscv_vfmul_vv_f32m2(p, __riscv_vreinterpret_v_i32m2_f32m2(e), vl);
}
static inline unsigned long cyc(void) { unsigned long c; __asm__ volatile("csrr %0, cycle" : "=r"(c)); return c; }
// Rotation = the backend's rot_slice for the tile width TK = a14 (0 = 3072): TK 3072 per 1024 block b: WHT(x * d1[(b % TK) & 1024 ..]) / 32;
//   TK 2048 per 2048 slice: WHT2048(x * d1[0..2048)) / sqrt(2048) = the two 1024 halves, then a butterfly across them.
// type 1 NORM_ROT: dst = rot(gamma * src / rms(src)), src = sel(xsel)+xoff [os floats = the hidden size, one TK slice], dst = sel(asel)+aoff,
//   gamma = in0+aqs, signs d1 = in0+pps (2048 floats), eps = bits of ppoff.
// type 2 SWIGLU_ROT: dst = rot per TK-slice of [silu(g) * u, zero pad], g = src[0..os), u = src[os..2*os), ooff = padded length
//   (multiple of TK, >= os); dst[os..ooff) must already be zero (zero pad blocks are not transformed: WHT of zero is zero; with TK 2048
//   a half-filled last slice's pad block gets the butterfly's copy of the filled half).
// type 3 NOP: nothing (the loop still adds the record's ws to the p1 slot: a matrix inside a merged weight buffer is addressed by
//   a leading NOP whose ws is its byte offset).
void ops_run(struct rec *r, char *in0, char *out) {
  if (r->type == 3) return;
  float *src = ptr(r->xsel, r->xoff, in0, out), *dst = ptr(r->asel, r->aoff, in0, out), *d1 = (float *)(in0 + r->pps);
  const unsigned long c0 = cyc(); const int n = (int)r->os; flush(d1, 2048 * 4);
  const int tk = r->a14 ? (int)r->a14 : 3072; const float sc = tk == 2048 ? 0.0220970869f : 0.03125f;
  if (r->type == 1) {
    float *g = (float *)(in0 + r->aqs); union { u32 i; float f; } e; e.i = r->ppoff;
    flush(src, (u64)n * 4); flush(g, (u64)n * 4);
    size_t vm = __riscv_vsetvlmax_e32m8(); vfloat32m8_t acc = __riscv_vfmv_v_f_f32m8(0.f, vm);
    for (int i = 0; i < n; ) { size_t vl = __riscv_vsetvl_e32m8(n - i); vfloat32m8_t v = __riscv_vle32_v_f32m8(src + i, vl);
      acc = __riscv_vfmacc_vv_f32m8_tu(acc, v, v, vl); i += (int)vl; }
    float ss = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m8_f32m1(acc, __riscv_vfmv_v_f_f32m1(0.f, 1), vm));
    const float k = sc / __builtin_sqrtf(ss / n + e.f);
    for (int b = 0; b < n; b += 1024) { const float *d = d1 + ((b % tk) & 1024);
      for (int i = 0; i < 1024; ) { size_t vl = __riscv_vsetvl_e32m8(1024 - i);
        vfloat32m8_t v = __riscv_vfmul_vv_f32m8(__riscv_vle32_v_f32m8(src + b + i, vl), __riscv_vle32_v_f32m8(g + b + i, vl), vl);
        v = __riscv_vfmul_vv_f32m8(__riscv_vfmul_vf_f32m8(v, k, vl), __riscv_vle32_v_f32m8(d + i, vl), vl);
        __riscv_vse32_v_f32m8(dst + b + i, v, vl); i += (int)vl; }
      wht1024(dst + b); if (tk == 2048 && (b % 2048) == 1024) cross1024(dst + b - 1024); }
    flush(dst, (u64)n * 4);
  } else if (r->type == 2) {
    const int tot = (int)r->ooff; flush(src, (u64)n * 8);
    for (int b = 0; b < n; b += 1024) { const float *d = d1 + ((b % tk) & 1024);
      for (int i = 0; i < 1024; ) { size_t vl = __riscv_vsetvl_e32m2(1024 - i);
        vfloat32m2_t gv = __riscv_vle32_v_f32m2(src + b + i, vl), uv = __riscv_vle32_v_f32m2(src + n + b + i, vl);
        vfloat32m2_t den = __riscv_vfadd_vf_f32m2(vexp(__riscv_vfneg_v_f32m2(gv, vl), vl), 1.f, vl);
        vfloat32m2_t q = __riscv_vfrec7_v_f32m2(den, vl);                         // 1/den: 7-bit estimate + 2 Newton steps
        q = __riscv_vfmul_vv_f32m2(q, __riscv_vfnmsac_vv_f32m2(__riscv_vfmv_v_f_f32m2(2.f, vl), den, q, vl), vl);
        q = __riscv_vfmul_vv_f32m2(q, __riscv_vfnmsac_vv_f32m2(__riscv_vfmv_v_f_f32m2(2.f, vl), den, q, vl), vl);
        vfloat32m2_t v = __riscv_vfmul_vv_f32m2(__riscv_vfmul_vv_f32m2(gv, uv, vl), q, vl);
        v = __riscv_vfmul_vv_f32m2(__riscv_vfmul_vf_f32m2(v, sc, vl), __riscv_vle32_v_f32m2(d + i, vl), vl);
        __riscv_vse32_v_f32m2(dst + b + i, v, vl); i += (int)vl; }
      wht1024(dst + b); if (tk == 2048 && (b % 2048) == 1024) cross1024(dst + b - 1024); }
    if (tk == 2048 && n % 2048) {                     // last slice half filled: [a, 0] -> [a, a]
      float *a = dst + n - 1024;
      for (int i = 0; i < 1024; ) { size_t vl = __riscv_vsetvl_e32m8(1024 - i); __riscv_vse32_v_f32m8(a + 1024 + i, __riscv_vle32_v_f32m8(a + i, vl), vl); i += (int)vl; } }
    flush(dst, (u64)tot * 4);
  }
  if (r->a13) { unsigned long *t = (unsigned long *)(out + r->a13); t[0] = cyc() - c0; t[1] = 0x43594331u; flush(t, 16); }
}
