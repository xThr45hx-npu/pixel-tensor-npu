// The steps between the matrices, on the NPU control core (RVV, VLEN 512, f32; doubles trap). Any shape up to 5 dimensions, read through strides, so permute, view, expand and slice cost nothing.
// Everything written here is flushed at once; a block writes to memory, its output is flushed before anybody reads it (kernels/jit/jit_p0.c). No libc, no globals.
#include <riscv_vector.h>
#include "graph.h"
typedef unsigned int u32; typedef unsigned long u64; typedef vfloat32m4_t V;
extern void flush(void *addr, u64 bytes);
#define VL(k) __riscv_vsetvl_e32m4((size_t)(k))
#define SET(f) __riscv_vfmv_v_f_f32m4(f, vl)
#define MADD(a, b, c) __riscv_vfmadd_vv_f32m4(a, b, c, vl)
static __attribute__((noinline)) V vexp(V x, size_t vl) {         // e^x, relative error about 1e-7; below -87: about 0
  x = __riscv_vfmin_vf_f32m4(__riscv_vfmax_vf_f32m4(x, -87.f, vl), 88.f, vl);
  vint32m4_t n = __riscv_vfcvt_x_f_v_i32m4(__riscv_vfmul_vf_f32m4(x, 1.44269504f, vl), vl); V nf = __riscv_vfcvt_f_x_v_f32m4(n, vl);
  V r = __riscv_vfnmsac_vf_f32m4(__riscv_vfnmsac_vf_f32m4(x, 0.693145752f, nf, vl), 1.42860677e-6f, nf, vl), p = SET(0.00138888892f);
  p = MADD(p, r, SET(0.00833333377f)); p = MADD(p, r, SET(0.0416666679f)); p = MADD(p, r, SET(0.166666672f)); p = MADD(p, r, SET(0.5f)); p = MADD(p, r, SET(1.f)); p = MADD(p, r, SET(1.f));
  return __riscv_vfmul_vv_f32m4(p, __riscv_vreinterpret_v_i32m4_f32m4(__riscv_vsll_vx_i32m4(__riscv_vadd_vx_i32m4(n, 127, vl), 23, vl)), vl);
}
static __attribute__((noinline)) V vlog(V x, size_t vl) {          // natural logarithm of positive values, relative error about 2e-7; 0 and below: about -88 or less, never NaN
  x = __riscv_vfmax_vf_f32m4(x, 1.17549435e-38f, vl); vint32m4_t i = __riscv_vsub_vx_i32m4(__riscv_vreinterpret_v_f32m4_i32m4(x), 0x3f3504f3, vl), e = __riscv_vsra_vx_i32m4(i, 23, vl);   // x = m 2^e, m in 0.7071 .. 1.4142
  V m = __riscv_vreinterpret_v_i32m4_f32m4(__riscv_vsub_vv_i32m4(__riscv_vreinterpret_v_f32m4_i32m4(x), __riscv_vsll_vx_i32m4(e, 23, vl), vl)), f = __riscv_vfsub_vf_f32m4(m, 1.f, vl), q = __riscv_vfcvt_f_x_v_f32m4(e, vl), z = __riscv_vfmul_vv_f32m4(f, f, vl), p = SET(7.0376836292e-2f);
  static const float C[8] = { -1.1514610310e-1f, 1.1676998740e-1f, -1.2420140846e-1f, 1.4249322787e-1f, -1.6668057665e-1f, 2.0000714765e-1f, -2.4999993993e-1f, 3.3333331174e-1f }; for (int k = 0; k < 8; ++k) p = MADD(p, f, SET(C[k]));
  p = __riscv_vfmul_vv_f32m4(__riscv_vfmul_vv_f32m4(p, f, vl), z, vl); p = __riscv_vfmacc_vf_f32m4(p, -2.12194440e-4f, q, vl); p = __riscv_vfmacc_vf_f32m4(p, -.5f, z, vl); return __riscv_vfmacc_vf_f32m4(__riscv_vfadd_vv_f32m4(f, p, vl), 0.693359375f, q, vl); }
static __attribute__((noinline)) V vsin(V x, int quarter, size_t vl) {   // sin(x + quarter * pi / 2), error about 1e-7 up to |x| = 8,000
  vint32m4_t n = __riscv_vfcvt_x_f_v_i32m4(__riscv_vfmul_vf_f32m4(x, 0.636619772f, vl), vl); V k = __riscv_vfcvt_f_x_v_f32m4(n, vl), y = __riscv_vfnmsac_vf_f32m4(x, 1.5703125f, k, vl); y = __riscv_vfnmsac_vf_f32m4(y, 4.83751297e-4f, k, vl); y = __riscv_vfnmsac_vf_f32m4(y, 7.54978995e-8f, k, vl); n = __riscv_vadd_vx_i32m4(n, quarter, vl);
  V z = __riscv_vfmul_vv_f32m4(y, y, vl), s = SET(-1.9515295891e-4f), c = SET(2.443315711809948e-5f); s = MADD(s, z, SET(8.3321608736e-3f)); s = MADD(s, z, SET(-1.6666654611e-1f)); s = __riscv_vfmacc_vv_f32m4(y, __riscv_vfmul_vv_f32m4(s, z, vl), y, vl);
  c = MADD(c, z, SET(-1.388731625493765e-3f)); c = MADD(c, z, SET(4.166664568298827e-2f)); c = __riscv_vfmul_vv_f32m4(__riscv_vfmul_vv_f32m4(c, z, vl), z, vl); c = __riscv_vfadd_vf_f32m4(__riscv_vfmacc_vf_f32m4(c, -.5f, z, vl), 1.f, vl);
  s = __riscv_vmerge_vvm_f32m4(s, c, __riscv_vmsne_vx_i32m4_b8(__riscv_vand_vx_i32m4(n, 1, vl), 0, vl), vl); return __riscv_vreinterpret_v_i32m4_f32m4(__riscv_vxor_vv_i32m4(__riscv_vreinterpret_v_f32m4_i32m4(s), __riscv_vsll_vx_i32m4(__riscv_vand_vx_i32m4(n, 2, vl), 30, vl), vl)); }
static __attribute__((noinline)) V verf(V x, size_t vl) {          // error function, error about 1.2e-7 (Numerical Recipes' erfc in Chebyshev form)
  V a = __riscv_vfabs_v_f32m4(x, vl), t = __riscv_vfrdiv_vf_f32m4(__riscv_vfmacc_vf_f32m4(SET(1.f), .5f, a, vl), 1.f, vl), p = SET(.17087277f); static const float C[9] = { -.82215223f, 1.48851587f, -1.13520398f, .27886807f, -.18628806f, .09678418f, .37409196f, 1.00002368f, -1.26551223f }; for (int k = 0; k < 9; ++k) p = MADD(p, t, SET(C[k]));
  p = __riscv_vfmul_vv_f32m4(t, vexp(__riscv_vfnmsac_vv_f32m4(p, a, a, vl), vl), vl); return __riscv_vfsgnj_vv_f32m4(__riscv_vfrsub_vf_f32m4(p, 1.f, vl), x, vl); }
static __attribute__((noinline)) V load(const float *p, long st, size_t vl) { return st == 1 ? __riscv_vle32_v_f32m4(p, vl) : st == 0 ? __riscv_vfmv_v_f_f32m4(*p, vl) : __riscv_vlse32_v_f32m4(p, st * 4, vl); }
static __attribute__((noinline)) float sum(V v) { const size_t m = __riscv_vsetvlmax_e32m4(); return __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(v, __riscv_vfmv_v_f_f32m1(0.f, 1), m)); }
// y [batch][rows][columns] = a [batch][rows][inner] x b [batch / n[4]][inner][columns], through strides. Two ways: columns of b side by side (add up rows of b), or the inner dimension side by side in both (dot products)
static void bmm(const struct g_step *r, const float *a, const float *b, float *y) {
  const long K = r->n[2], N = r->n[3]; const int *A = r->sa, *B = r->sb, *Y = r->sy; const size_t m1 = __riscv_vsetvlmax_e32m1();
  for (long i = 0; i < r->n[0]; ++i) for (long m = 0; m < r->n[1]; ++m) { const float *pa = a + i * A[0] + m * A[1], *pb = b + i / r->n[4] * B[0]; float *py = y + i * Y[0] + m * Y[1];
    if (B[2] == 1) for (long j = 0; j < N;) { const size_t vl = __riscv_vsetvl_e32m4((size_t)(N - j)); V s = __riscv_vfmv_v_f_f32m4(0.f, vl); for (long k = 0; k < K; ++k) s = __riscv_vfmacc_vf_f32m4(s, pa[k * A[2]], __riscv_vle32_v_f32m4(pb + k * B[1] + j, vl), vl); __riscv_vse32_v_f32m4(py + j, s, vl); j += (long)vl; }
    else for (long j = 0; j < N; ++j) { const float *pc = pb + j * B[2]; vfloat32m1_t t = __riscv_vfmv_v_f_f32m1(0.f, m1); for (long k = 0; k < K;) { const size_t vl = VL(K - k); t = __riscv_vfredusum_vs_f32m4_f32m1(__riscv_vfmul_vv_f32m4(__riscv_vle32_v_f32m4(pa + k, vl), __riscv_vle32_v_f32m4(pc + k, vl), vl), t, vl); k += (long)vl; } py[j * Y[2]] = __riscv_vfmv_f_s_f32m1_f32(t); } }
}
// softmax for heads that lie side by side: the vectors run over the heads, so nothing has to be added inside a vector
static void softheads(const struct g_step *r, const float *a, const float *m, float *y) { const long T = r->n[2], H = r->n[3];
  for (long i = 0; i < r->n[1]; ++i, a += T * H, y += T * H, m += r->sb[1]) for (long h = 0; h < H;) { const size_t vl = VL(H - h); V x = SET(-3.4e38f), s = SET(0.f);
    for (long j = 0; j < T; ++j) x = __riscv_vfmax_vv_f32m4(x, __riscv_vfadd_vf_f32m4(__riscv_vle32_v_f32m4(a + j * H + h, vl), m[j * r->sb[2]], vl), vl);
    for (long j = 0; j < T; ++j) { const V e = vexp(__riscv_vfsub_vv_f32m4(__riscv_vfadd_vf_f32m4(__riscv_vle32_v_f32m4(a + j * H + h, vl), m[j * r->sb[2]], vl), x, vl), vl); s = __riscv_vfadd_vv_f32m4(s, e, vl); __riscv_vse32_v_f32m4(y + j * H + h, e, vl); }
    s = __riscv_vfrdiv_vf_f32m4(s, 1.f, vl); for (long j = 0; j < T; ++j) __riscv_vse32_v_f32m4(y + j * H + h, __riscv_vfmul_vv_f32m4(__riscv_vle32_v_f32m4(y + j * H + h, vl), s, vl), vl); h += (long)vl; } }
typedef vuint16m2_t U;
#define BF_IN(u) __riscv_vreinterpret_v_u32m4_f32m4(__riscv_vsll_vx_u32m4(__riscv_vzext_vf2_u32m4(u, vl), 16, vl))
static __attribute__((noinline)) V wide(U u, int bf, size_t vl) { return bf ? BF_IN(u) : __riscv_vfwcvt_f_f_v_f32m4(__riscv_vreinterpret_v_u16m2_f16m2(u), vl); }   // 16 bits -> f32
static __attribute__((noinline)) U narrow(V v, int bf, size_t vl) { if (!bf) return __riscv_vreinterpret_v_f16m2_u16m2(__riscv_vfncvt_f_f_w_f16m2(v, vl)); const vuint32m4_t x = __riscv_vreinterpret_v_f32m4_u32m4(v); return __riscv_vnsrl_wx_u16m2(__riscv_vadd_vv_u32m4(__riscv_vadd_vx_u32m4(x, 0x7fff, vl), __riscv_vand_vx_u32m4(__riscv_vsrl_vx_u32m4(x, 16, vl), 1, vl), vl), 16, vl); }   // to the nearest, ties to even
// Rotary position: (x0, x1) -> (x0 cos - x1 sin, x0 sin + x1 cos)
static void turn(const struct g_step *r, const float *a, const float *cs, float *y) { const long h = r->n[4] / 2, W = r->n[2];
  for (long i = 0; i < r->n[1]; ++i) for (long t = 0; t < W; ++t) { const float *x = a + i * r->sa[1] + t * r->sa[2], *c = cs + t * h, *s = cs + (W + t) * h; float *z = y + i * r->sy[1] + t * r->sy[2]; for (long j = 0; j < h;) { const size_t vl = __riscv_vsetvl_e32m2((size_t)(h - j)); vfloat32m2_t x0, x1; const vfloat32m2_t vc = __riscv_vle32_v_f32m2(c + j, vl), vs = __riscv_vle32_v_f32m2(s + j, vl);
      if (r->n[3]) { const vfloat32m2x2_t q = __riscv_vlseg2e32_v_f32m2x2(x + 2 * j, vl); x0 = __riscv_vget_v_f32m2x2_f32m2(q, 0); x1 = __riscv_vget_v_f32m2x2_f32m2(q, 1); } else { x0 = __riscv_vle32_v_f32m2(x + j, vl); x1 = __riscv_vle32_v_f32m2(x + h + j, vl); }
      const vfloat32m2_t y0 = __riscv_vfnmsac_vv_f32m2(__riscv_vfmul_vv_f32m2(x0, vc, vl), x1, vs, vl), y1 = __riscv_vfmacc_vv_f32m2(__riscv_vfmul_vv_f32m2(x0, vs, vl), x1, vc, vl);
      if (r->n[3]) __riscv_vsseg2e32_v_f32m2x2(z + 2 * j, __riscv_vcreate_v_f32m2x2(y0, y1), vl); else { __riscv_vse32_v_f32m2(z + j, y0, vl); __riscv_vse32_v_f32m2(z + h + j, y1, vl); } j += (long)vl; } } }
// Attention over a cache. Every cached row is loaded once for up to Q query rows, and only the range of rows that somebody may see is touched: the time follows the words that are there, not the size of the cache.
// Measured on the G6 (cycles): f32 load or multiply-add of 64 values 8, slide or add of 16 values 2, but adding up inside one vector 29 to 45. So the sums of 16 rows are added up together (sums16), about 8 cycles each.
#define Q 4
typedef vfloat32m1_t V1;
static inline __attribute__((always_inline)) V row(const char *p, int half, size_t vl) { return half == 2 ? BF_IN(__riscv_vle16_v_u16m2((const unsigned short *)p, vl)) : half ? __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2((const _Float16 *)p, vl), vl) : __riscv_vle32_v_f32m4((const float *)p, vl); }
static inline __attribute__((always_inline)) V1 fold(V v) { const size_t m = __riscv_vsetvlmax_e32m1(); return __riscv_vfadd_vv_f32m1(__riscv_vfadd_vv_f32m1(__riscv_vget_v_f32m4_f32m1(v, 0), __riscv_vget_v_f32m4_f32m1(v, 1), m), __riscv_vfadd_vv_f32m1(__riscv_vget_v_f32m4_f32m1(v, 2), __riscv_vget_v_f32m4_f32m1(v, 3), m), m); }
static inline __attribute__((always_inline)) vbool32_t lanes(unsigned bits) { return __riscv_vreinterpret_v_u32m1_b32(__riscv_vmv_s_x_u32m1(bits, 1)); }
static inline __attribute__((always_inline)) V1 two(V1 a, V1 b, vbool32_t up, vbool32_t down, size_t o) { const V1 x = __riscv_vslideup_vx_f32m1_mu(up, a, b, o, 16), y = __riscv_vslidedown_vx_f32m1_mu(down, b, a, o, 16); return __riscv_vfadd_vv_f32m1(x, y, 16); }   // lanes with bit o: sums of b, the others: sums of a
static __attribute__((noinline)) void sums16(const float *b, float *o) {   // o[i] = sum of the 16 values of row i. The rows lie in the order of their number with its four bits turned around
  vbool32_t u = lanes(0xff00), d = lanes(0x00ff); V1 a0, a1, a2, a3, a4, a5, a6, a7;
#define L(i) __riscv_vle32_v_f32m1(b + 16 * (i), 16)
  a0 = two(L(0), L(1), u, d, 8); a1 = two(L(2), L(3), u, d, 8); a2 = two(L(4), L(5), u, d, 8); a3 = two(L(6), L(7), u, d, 8); a4 = two(L(8), L(9), u, d, 8); a5 = two(L(10), L(11), u, d, 8); a6 = two(L(12), L(13), u, d, 8); a7 = two(L(14), L(15), u, d, 8);
#undef L
  u = lanes(0xf0f0); d = lanes(0x0f0f); a0 = two(a0, a1, u, d, 4); a2 = two(a2, a3, u, d, 4); a4 = two(a4, a5, u, d, 4); a6 = two(a6, a7, u, d, 4); u = lanes(0xcccc); d = lanes(0x3333); a0 = two(a0, a2, u, d, 2); a4 = two(a4, a6, u, d, 2); u = lanes(0xaaaa); d = lanes(0x5555); __riscv_vse32_v_f32m1(o, two(a0, a4, u, d, 1), 16); }
static void range(const float *m, long st, long M, int *lo, int *hi) { *lo = (int)M; *hi = 0; for (long i = 0; i < M;) { const size_t vl = VL(M - i); const vbool8_t b = __riscv_vmfgt_vf_f32m4_b8(load(m + i * st, st, vl), -1e9f, vl); const long f = __riscv_vfirst_m_b8(b, vl); if (f >= 0) { if (*lo == M) *lo = (int)(i + f); *hi = (int)i + 1 + (int)__riscv_vmv_x_s_i32m1_i32(__riscv_vredmax_vs_i32m4_i32m1_m(b, __riscv_vreinterpret_v_u32m4_i32m4(__riscv_vid_v_u32m4(vl)), __riscv_vmv_s_x_i32m1(0, 1), vl)); } i += (long)vl; } }
static void attention(const struct g_step *r, const float *q, const char *k, const char *v, const float *mask, float *w, float *y) {
  static const unsigned char REV[16] = { 0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15 }; const long H = r->n[0], T = r->n[1], M = r->n[2], Z = r->n[3], R = r->n[4], S = M + 64; const int half = r->half & G_HALF_B ? r->half & G_BF16 ? 2 : 1 : 0; const long e = half ? 2 : 4; const float scale = *(const float *)&r->more[3]; float *B = w + Q * S; int *see = (int *)(B + Q * 256); const size_t vm = __riscv_vsetvlmax_e32m4();
  for (long t = 0; t < T; ++t) if (mask) range(mask + t * r->sb[2], r->sb[3], M, see + 2 * t, see + 2 * t + 1); else see[2 * t] = 0, see[2 * t + 1] = (int)M;
  for (long g = 0; g < H / R; ++g) { const char *kg = k + g * r->sb[0] * e, *vg = v + g * r->sa[2] * e;
    for (long u = 0; u < T * R;) { long nq = T * R - u; if (nq > Q) nq = Q; long lo = M, hi = 0; for (long t = u / R; t <= (u + nq - 1) / R; ++t) { if (see[2 * t] < lo) lo = see[2 * t]; if (see[2 * t + 1] > hi) hi = see[2 * t + 1]; } const long n = hi > lo ? hi - lo : 0;
      const float *qp[Q]; float *yp[Q]; for (long j = 0; j < Q; ++j) { const long c = u + (j < nq ? j : 0), h = g * R + c % R, t = c / R; qp[j] = q + h * r->sa[0] + t * r->sa[1]; yp[j] = y + h * r->sy[0] + t * r->sy[1]; }
#define EACH(X) X(0) X(1) X(2) X(3)
      { const size_t vl = VL(Z); V q0 = __riscv_vfmv_v_f_f32m4(0.f, vm), q1 = q0, q2 = q0, q3 = q0; const V none = q0; q0 = __riscv_vle32_v_f32m4_tu(q0, qp[0], vl); q1 = __riscv_vle32_v_f32m4_tu(q1, qp[1], vl); q2 = __riscv_vle32_v_f32m4_tu(q2, qp[2], vl); q3 = __riscv_vle32_v_f32m4_tu(q3, qp[3], vl);
        for (long i = 0; i < n; i += 16) { const long c = n - i < 16 ? n - i : 16; for (long m = 0; m < c; ++m) { const char *kp = kg + (lo + i + m) * (long)r->sb[1] * e; const V x = row(kp, half, vl); float *o = B + 16 * REV[m];
#define DOT(j) if (nq > j) { V p = __riscv_vfmul_vv_f32m4_tu(none, x, q##j, vl); for (long z = (long)vl; z < Z;) { const size_t l2 = VL(Z - z); p = __riscv_vfmacc_vv_f32m4_tu(p, row(kp + z * e, half, l2), __riscv_vle32_v_f32m4(qp[j] + z, l2), l2); z += (long)l2; } __riscv_vse32_v_f32m1(o + j * 256, fold(p), 16); }
            EACH(DOT) }
          for (long m = c; m < 16; ++m) for (long j = 0; j < nq; ++j) __riscv_vse32_v_f32m1(B + 16 * REV[m] + j * 256, __riscv_vfmv_v_f_f32m1(0.f, 16), 16); for (long j = 0; j < nq; ++j) sums16(B + j * 256, w + j * S + i); } }
      for (long j = 0; j < nq; ++j) { float *o = w + j * S; const float *mr = mask ? mask + (u + j) / R * r->sb[2] + lo * r->sb[3] : 0; V mx = __riscv_vfmv_v_f_f32m4(-3.4e38f, vm); for (long i = 0; i < n;) { const size_t vl = VL(n - i); V x = __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(o + i, vl), scale, vl); if (mr) x = __riscv_vfadd_vv_f32m4(x, __riscv_vfmax_vf_f32m4(load(mr + i * r->sb[3], r->sb[3], vl), -1e30f, vl), vl); __riscv_vse32_v_f32m4(o + i, x, vl); mx = __riscv_vfmax_vv_f32m4_tu(mx, mx, x, vl); i += (long)vl; }
        const float top = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredmax_vs_f32m4_f32m1(mx, __riscv_vfmv_v_f_f32m1(-3.4e38f, 1), vm)); V s = __riscv_vfmv_v_f_f32m4(0.f, vm); for (long i = 0; i < n;) { const size_t vl = VL(n - i); const V x = vexp(__riscv_vfsub_vf_f32m4(__riscv_vle32_v_f32m4(o + i, vl), top, vl), vl); s = __riscv_vfadd_vv_f32m4_tu(s, s, x, vl); __riscv_vse32_v_f32m4(o + i, x, vl); i += (long)vl; }
        const float f = 1.f / sum(s); for (long i = 0; i < n;) { const size_t vl = VL(n - i); __riscv_vse32_v_f32m4(o + i, __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(o + i, vl), f, vl), vl); i += (long)vl; } }
      for (long z = 0; z < Z;) { const size_t vl = VL(Z - z); V y0 = __riscv_vfmv_v_f_f32m4(0.f, vl), y1 = y0, y2 = y0, y3 = y0; for (long i = 0; i < n; ++i) { const V x = row(vg + ((lo + i) * (long)r->sa[3] + z) * e, half, vl);
#define MIX(j) if (nq > j) y##j = __riscv_vfmacc_vf_f32m4(y##j, w[j * S + i], x, vl);
          EACH(MIX) }
#define OUT(j) if (nq > j) __riscv_vse32_v_f32m4(yp[j] + z, y##j, vl);
        EACH(OUT) z += (long)vl; }
      u += nq; } }
  flush(w, (u64)(Q * S + Q * 256 + 2 * T) * 4); }                 // a later step may use this place for a block's output: nothing of it may stay behind in the cache
#undef Q
// Linear attention with a state per head (gated delta net). The rows of the state are looked at 16 at a time: their products with k and q are added up together (sums16), then the same rows, still in the cache, get their correction.
static const unsigned char TURNED[16] = { 0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15 };
static void delta(const struct g_step *r, const float *q, const float *k, const float *v, const float *gate, const float *beta, const float *state, float *slots, const float *number, float *y) {
  if (number) { long i = (long)*number; i = i < 0 ? 0 : i > r->sy[2] ? r->sy[2] : i; state += i * r->sy[0]; }
  const long K = r->n[0], T = r->n[1], H = r->n[2], S = r->n[3], HQ = r->n[4]; float *w = y + r->sy[3], *d = w + 512, *o = w + 528, *e = w + 576; const size_t vm = __riscv_vsetvlmax_e32m4(); const float scale = 1.f / __builtin_sqrtf((float)S);
  for (long i = 0; i < T * H;) { const size_t vl = VL(T * H - i); __riscv_vse32_v_f32m4(e + i, vexp(__riscv_vle32_v_f32m4(gate + i, vl), vl), vl); i += (long)vl; }
  for (long h = 0; h < H; ++h) for (long t = 0; t < T; ++t) { const float *kt = k + h % HQ * r->sb[1] + t * r->sb[0], *qt = q + h % HQ * r->sa[1] + t * r->sa[0], *vt = v + h * r->sa[3] + t * r->sa[2]; float *yt = y + (t * H + h) * S; const long back = T - 1 - t, slot = back < K ? back : K - 1; float *to = slots + slot * r->sy[1] + h * S * S; const float *from = t ? slots + (back + 1 < K ? back + 1 : K - 1) * r->sy[1] + h * S * S : state + h * S * S;
      const float g = e[t * H + h], b = beta[t * H + h]; V s = __riscv_vfmv_v_f_f32m4(0.f, vm); for (long z = 0; z < S;) { const size_t vl = VL(S - z); s = __riscv_vfmacc_vv_f32m4_tu(s, __riscv_vle32_v_f32m4(kt + z, vl), __riscv_vle32_v_f32m4(qt + z, vl), vl); z += (long)vl; } const float kq = sum(s);
      for (long j = 0; j < S; j += 16) { for (long m = 0; m < 16; ++m) { const float *x = from + (j + m) * S; V a = __riscv_vfmv_v_f_f32m4(0.f, vm), c = a; for (long z = 0; z < S;) { const size_t vl = VL(S - z); const V u = __riscv_vle32_v_f32m4(x + z, vl); a = __riscv_vfmacc_vv_f32m4_tu(a, u, __riscv_vle32_v_f32m4(kt + z, vl), vl); c = __riscv_vfmacc_vv_f32m4_tu(c, u, __riscv_vle32_v_f32m4(qt + z, vl), vl); z += (long)vl; } __riscv_vse32_v_f32m1(w + 16 * TURNED[m], fold(a), 16); __riscv_vse32_v_f32m1(w + 256 + 16 * TURNED[m], fold(c), 16); }
        sums16(w, d); sums16(w + 256, o); const V1 f = __riscv_vfmul_vf_f32m1(__riscv_vfnmsac_vf_f32m1(__riscv_vle32_v_f32m1(vt + j, 16), g, __riscv_vle32_v_f32m1(d, 16), 16), b, 16); __riscv_vse32_v_f32m1(d, f, 16); __riscv_vse32_v_f32m1(yt + j, __riscv_vfmul_vf_f32m1(__riscv_vfmacc_vf_f32m1(__riscv_vfmul_vf_f32m1(__riscv_vle32_v_f32m1(o, 16), g, 16), kq, f, 16), scale, 16), 16);
        for (long m = 0; m < 16; ++m) { const float *x = from + (j + m) * S; float *z2 = to + (j + m) * S; const float c = d[m]; for (long z = 0; z < S;) { const size_t vl = VL(S - z); __riscv_vse32_v_f32m4(z2 + z, __riscv_vfmacc_vf_f32m4(__riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(x + z, vl), g, vl), c, __riscv_vle32_v_f32m4(kt + z, vl), vl), vl); z += (long)vl; } } } }
  flush(y, (u64)(T * H * S) * 4); for (long i = 0; i < K && i < T; ++i) flush(slots + i * r->sy[1], (u64)(H * S * S) * 4); flush(w, (u64)(576 + T * H) * 4); }
// Fast Hadamard transform of one row: 6 stages inside every 64 values, then the rest with whole vectors, two stages at a time
static void hadamard(const float *a, float *y, long N) { const size_t vl = VL(64), v1 = 16; const float scale = 1.f / __builtin_sqrtf((float)N); const vuint32m1_t id = __riscv_vid_v_u32m1(v1); const vuint32m1_t i8 = __riscv_vxor_vx_u32m1(id, 8, v1), i4 = __riscv_vxor_vx_u32m1(id, 4, v1), i2 = __riscv_vxor_vx_u32m1(id, 2, v1), i1 = __riscv_vxor_vx_u32m1(id, 1, v1); const vbool32_t m8 = lanes(0xff00), m4 = lanes(0xf0f0), m2 = lanes(0xcccc), m1 = lanes(0xaaaa);
#define FLY(x, i, m) { const V1 w_ = __riscv_vrgather_vv_f32m1(x, i, v1); x = __riscv_vfsub_vv_f32m1_mu(m, __riscv_vfadd_vv_f32m1(w_, x, v1), w_, x, v1); }
#define FOUR(x) FLY(x, i8, m8) FLY(x, i4, m4) FLY(x, i2, m2) FLY(x, i1, m1)
  for (long c = 0; c < N; c += 64) { const V x = __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(a + c, vl), scale, vl); const V1 x0 = __riscv_vget_v_f32m4_f32m1(x, 0), x1 = __riscv_vget_v_f32m4_f32m1(x, 1), x2 = __riscv_vget_v_f32m4_f32m1(x, 2), x3 = __riscv_vget_v_f32m4_f32m1(x, 3), a0 = __riscv_vfadd_vv_f32m1(x0, x1, v1), a1 = __riscv_vfsub_vv_f32m1(x0, x1, v1), a2 = __riscv_vfadd_vv_f32m1(x2, x3, v1), a3 = __riscv_vfsub_vv_f32m1(x2, x3, v1);
    V1 b0 = __riscv_vfadd_vv_f32m1(a0, a2, v1), b1 = __riscv_vfadd_vv_f32m1(a1, a3, v1), b2 = __riscv_vfsub_vv_f32m1(a0, a2, v1), b3 = __riscv_vfsub_vv_f32m1(a1, a3, v1); FOUR(b0) FOUR(b1) FOUR(b2) FOUR(b3) __riscv_vse32_v_f32m4(y + c, __riscv_vcreate_v_f32m1_f32m4(b0, b1, b2, b3), vl); }
  long s = 64; for (; s * 4 <= N; s *= 4) for (long i = 0; i < N; i += 4 * s) for (long j = i; j < i + s; j += 64) { V x0 = __riscv_vle32_v_f32m4(y + j, vl), x1 = __riscv_vle32_v_f32m4(y + j + s, vl); const V a0 = __riscv_vfadd_vv_f32m4(x0, x1, vl), a1 = __riscv_vfsub_vv_f32m4(x0, x1, vl); x0 = __riscv_vle32_v_f32m4(y + j + 2 * s, vl); x1 = __riscv_vle32_v_f32m4(y + j + 3 * s, vl); const V a2 = __riscv_vfadd_vv_f32m4(x0, x1, vl), a3 = __riscv_vfsub_vv_f32m4(x0, x1, vl);
      __riscv_vse32_v_f32m4(y + j, __riscv_vfadd_vv_f32m4(a0, a2, vl), vl); __riscv_vse32_v_f32m4(y + j + 2 * s, __riscv_vfsub_vv_f32m4(a0, a2, vl), vl); __riscv_vse32_v_f32m4(y + j + s, __riscv_vfadd_vv_f32m4(a1, a3, vl), vl); __riscv_vse32_v_f32m4(y + j + 3 * s, __riscv_vfsub_vv_f32m4(a1, a3, vl), vl); }
  if (s < N) for (long j = 0; j < s; j += 64) { const V x0 = __riscv_vle32_v_f32m4(y + j, vl), x1 = __riscv_vle32_v_f32m4(y + j + s, vl); __riscv_vse32_v_f32m4(y + j, __riscv_vfadd_vv_f32m4(x0, x1, vl), vl); __riscv_vse32_v_f32m4(y + j + s, __riscv_vfsub_vv_f32m4(x0, x1, vl), vl); } }
// Places of the k largest values, the largest first. Most vectors hold nothing above the smallest one kept, so this is little more than reading
static void topk(const float *a, long n, long k, float *y) { float v[128]; long have = 0; for (long j = 0; j < n;) { const size_t vl = VL(have < k ? (k - have < n - j ? k - have : n - j) : n - j); const V x = __riscv_vle32_v_f32m4(a + j, vl); vbool8_t m = have < k ? __riscv_vmset_m_b8(vl) : __riscv_vmfgt_vf_f32m4_b8(x, v[k - 1], vl);
    for (long p; (p = __riscv_vfirst_m_b8(m, vl)) >= 0; m = __riscv_vmand_mm_b8(m, __riscv_vmsgtu_vx_u32m4_b8(__riscv_vid_v_u32m4(vl), (u32)p, vl), vl)) { const float f = a[j + p]; if (have == k && !(f > v[k - 1])) continue; long q = have < k ? have++ : k - 1; while (q > 0 && v[q - 1] < f) { v[q] = v[q - 1]; y[q] = y[q - 1]; --q; } v[q] = f; y[q] = (float)(j + p); } j += (long)vl; } }
// ---- the steps around the attention blocks (kernels/jit/attention.hpp)
static void zero(float *p, long n) { for (long i = 0; i < n;) { const size_t vl = VL(n - i); __riscv_vse32_v_f32m4(p + i, __riscv_vfmv_v_f_f32m4(0.f, vl), vl); i += (long)vl; } }
static inline long lane(unsigned how, long h) { const long R = how & 255, cp = how >> 8 & 255; return h % R / cp * 8 + h / R * cp + h % R % cp; }
static void lanes_row(const struct g_step *r, const char *a, char *y) {   // one row: [heads][values] -> [values][lanes]
  const int ha = r->half & G_HALF_A, hy = r->half & G_HALF_Y, bf = r->half & G_BF16; const long H = r->n[0], L = r->n[2], Z = r->n[4], cp = r->more[0] >> 8 & 255, many = r->more[3] ? cp : 1, ea = ha ? 2 : 4, ey = hy ? 2 : 4;
  for (long h = 0; h < H; ++h) { const char *p = a + h * r->sa[0] * ea; char *q = y + (r->more[3] ? h * cp : lane(r->more[0], h)) * ey; for (long z = 0; z < Z;) { const size_t vl = VL(Z - z); if (ha && hy && !bf) { const U u = __riscv_vle16_v_u16m2((const unsigned short *)p + z, vl); for (long k = 0; k < many; ++k) __riscv_vsse16_v_u16m2((unsigned short *)q + z * L + k, L * 2, u, vl); }
      else { const V v = ha ? wide(__riscv_vle16_v_u16m2((const unsigned short *)p + z, vl), bf, vl) : __riscv_vle32_v_f32m4((const float *)p + z, vl); if (hy) { const U u = narrow(v, 0, vl); for (long k = 0; k < many; ++k) __riscv_vsse16_v_u16m2((unsigned short *)q + z * L + k, L * 2, u, vl); } else __riscv_vsse32_v_f32m4((float *)q + z * L, L * 4, v, vl); } z += (long)vl; } } }
static void to_lanes(const struct g_step *r, const char *a, const float *b, char *y) { const long ea = r->half & G_HALF_A ? 2 : 4, row = (long)r->n[4] * r->n[2] * (r->half & G_HALF_Y ? 2 : 4); const int all = !r->more[1] || r->more[2]; const long n = all ? r->n[1] : r->n[3], from = !all && r->more[1] == 2 ? (long)b[0] : 0;
  for (long i = 0; i < n; ++i) { const long k = all ? i : r->more[1] == 2 ? from + i : (long)b[i]; if (k < 0 || k >= r->n[1]) continue; zero((float *)(y + k * row), row / 4); lanes_row(r, a + k * r->sa[1] * ea, y + k * row); if (!all) flush(y + k * row, (u64)row); } if (all) { if (!r->more[1] && r->n[3]) zero((float *)(y + n * row), r->n[3] * row / 4); flush(y, (u64)(n + (r->more[1] ? 0 : r->n[3])) * (u64)row); } }   // n3 empty rows behind them: whatever lay there before must not be read as numbers
static inline __attribute__((always_inline)) V exp0(V x, size_t vl) { x = __riscv_vfmax_vf_f32m4(x, -80.f, vl); const vint32m4_t n = __riscv_vfcvt_x_f_v_i32m4(__riscv_vfmul_vf_f32m4(x, 1.44269504f, vl), vl); const V f = __riscv_vfnmsac_vf_f32m4(x, 0.693147181f, __riscv_vfcvt_f_x_v_f32m4(n, vl), vl); V p = __riscv_vfmul_vf_f32m4(f, 0.0418978221f, vl); p = __riscv_vfadd_vf_f32m4(p, 0.166666672f, vl); p = __riscv_vfmadd_vv_f32m4(p, f, SET(0.499985f), vl); p = MADD(p, f, SET(1.f)); p = MADD(p, f, SET(1.f));
  return __riscv_vreinterpret_v_i32m4_f32m4(__riscv_vadd_vv_i32m4(__riscv_vreinterpret_v_f32m4_i32m4(p), __riscv_vsll_vx_i32m4(n, 23, vl), vl)); }   // e^x for x <= 0, about 2e-5 off: the result goes on in fp16
static void softlanes(const struct g_step *r, float *sums, const float *mask, float *S) { const long T = r->n[0], M = r->n[1], L = r->n[2], P = r->n[3], N = r->n[4], TT = r->more[1], K = 64 / L; const size_t vm = __riscv_vsetvlmax_e32m4(); float tmp[64];
  for (long t = 0; t < T; ++t) { const float *mr = r->more[0] ? 0 : mask + t * r->sb[2]; int lo = 0, hi = (int)M, plain = 1; if (mr) { range(mr, r->sb[3], M, &lo, &hi); for (long m = lo; m < hi && plain;) { const size_t vl = VL(hi - m); plain = __riscv_vfirst_m_b8(__riscv_vmfne_vf_f32m4_b8(load(mr + m * r->sb[3], r->sb[3], vl), 0.f, vl), vl) < 0; m += (long)vl; } }
    V mx = __riscv_vfmv_v_f_f32m4(-3.4e38f, vm), su = __riscv_vfmv_v_f_f32m4(0.f, vm);
#define PIECES for (long c = 0; c < N; ++c) { float *s = S + (c * TT + t) * P * L; const long m0 = c * P, a = lo > m0 ? lo - m0 : 0, e = hi - m0 < P ? hi - m0 : P;
    PIECES if (!plain) for (long m = a; m < e; ++m) { const size_t vl = VL(L); float z = mr[(m0 + m) * r->sb[3]]; z = z > -1e30f ? z : -1e30f; __riscv_vse32_v_f32m4(s + m * L, __riscv_vfadd_vf_f32m4(__riscv_vle32_v_f32m4(s + m * L, vl), z, vl), vl); } for (long m = a; m < e; m += K) { const size_t vl = VL((e - m < K ? e - m : K) * L); mx = __riscv_vfmax_vv_f32m4_tu(mx, mx, __riscv_vle32_v_f32m4(s + m * L, vl), vl); } }
    __riscv_vse32_v_f32m4(tmp, mx, vm); { const size_t vl = VL(L); V q = __riscv_vle32_v_f32m4(tmp, vl); for (long k = 1; k < K; ++k) q = __riscv_vfmax_vv_f32m4(q, __riscv_vle32_v_f32m4(tmp + k * L, vl), vl); for (long k = 0; k < K; ++k) __riscv_vse32_v_f32m4(tmp + k * L, q, vl); } mx = __riscv_vle32_v_f32m4(tmp, vm);
    PIECES if (a >= e) { zero(s, P * L); continue; } zero(s, a * L); zero(s + e * L, (P - e) * L); for (long m = a; m < e; m += K) { const size_t vl = VL((e - m < K ? e - m : K) * L); const V x = exp0(__riscv_vfsub_vv_f32m4(__riscv_vle32_v_f32m4(s + m * L, vl), mx, vl), vl); su = __riscv_vfadd_vv_f32m4_tu(su, su, x, vl); __riscv_vse32_v_f32m4(s + m * L, __riscv_vfmul_vf_f32m4(x, 16384.f, vl), vl); } }
#undef PIECES
    __riscv_vse32_v_f32m4(tmp, su, vm); { const size_t vl = VL(L); V q = __riscv_vle32_v_f32m4(tmp, vl); for (long k = 1; k < K; ++k) q = __riscv_vfadd_vv_f32m4(q, __riscv_vle32_v_f32m4(tmp + k * L, vl), vl); __riscv_vse32_v_f32m4(sums + t * L, __riscv_vfmax_vf_f32m4(q, 1e-30f, vl), vl); } }
  flush(sums, (u64)T * (u64)L * 4); flush(S, (u64)N * (u64)TT * (u64)P * (u64)L * 4); }
static void gather(const struct g_step *r, float *a, const float *sums, float *y) { const long T = r->n[0], H = r->n[1], L = r->n[2], N = r->n[3], Z = r->n[4];
  for (long t = 0; t < T; ++t) { float *p = a + t * r->sa[1]; if (N > 1) for (long i = 0; i < Z * L;) { const size_t vl = VL(Z * L - i); V v = __riscv_vle32_v_f32m4(p + i, vl); for (long k = 1; k < N; ++k) v = __riscv_vfadd_vv_f32m4(v, __riscv_vle32_v_f32m4(p + k / 16 * r->sa[2] + k % 16 * r->sa[0] + i, vl), vl); __riscv_vse32_v_f32m4(p + i, v, vl); i += (long)vl; }
    for (long h = 0; h < H; ++h) { const long l = lane(r->more[0], h); const float f = 1.f / sums[t * L + l]; float *q = y + h * r->sy[0] + t * r->sy[1]; for (long z = 0; z < Z;) { const size_t vl = VL(Z - z); __riscv_vse32_v_f32m4(q + z, __riscv_vfmul_vf_f32m4(__riscv_vlse32_v_f32m4(p + z * L + l, L * 4, vl), f, vl), vl); z += (long)vl; } } }
  for (long t = 0; N > 1 && t < T; ++t) flush(a + t * r->sa[1], (u64)Z * (u64)L * 4); }   // the sums were written over the first part: nothing of that may stay behind in the cache
void ops_run(const struct g_step *r, char *in0, char *out, char *p1, long *shift) {
#define AT(o) ((float *)((o) >> 31 ? out + ((u64)((o) & 0x3fffffffu) << 2) : (o) >> 30 & 1 ? p1 + ((u64)((o) & 0x3fffffffu) << 6) : in0 + ((u64)((o) & 0x3fffffffu) << 2)))
  const float *a = AT(r->a), *b = AT(r->b); float *y = AT(r->y);
  if (r->op == G_AT) { long v = (long)*a; v = v < 0 ? 0 : v > r->n[1] ? r->n[1] : v; shift[r->n[0]] += v * r->n[2]; return; }
  const int ha = r->half & G_HALF_A, hy = r->half & G_HALF_Y, bf = r->half & G_BF16; if (ha) a = (const float *)((const char *)a + shift[1] * 2); else a += shift[1]; if (hy) y = (float *)((char *)y + shift[0] * 2); else y += shift[0]; b += shift[2]; shift[0] = shift[1] = shift[2] = 0; const int op = r->op; const long n = r->n[4]; u64 bytes = 4;
  if (op == G_FLUSH) { y = (float *)a; bytes = (u64)n * 4; }
  else if (op == G_BMM) { bmm(r, a, b, y); bytes = ((u64)(r->n[0] - 1) * (u64)r->sy[0] + (u64)(r->n[1] - 1) * (u64)r->sy[1] + (u64)(r->n[3] - 1) * (u64)r->sy[2] + 1) * 4; }
  else if (op == G_SOFTHEADS) { softheads(r, a, b, y); bytes = (u64)r->n[1] * (u64)r->n[2] * (u64)r->n[3] * 4; }
  else if (op == G_TAKE) { for (long i = 0; i < r->n[3]; ++i) { long k = (long)a[i * r->sa[3]]; k = k < 0 ? 0 : k > r->n[1] ? r->n[1] : k; float *py = y + i * r->sy[3]; const int w = r->n[2];
      if (!w) { const float *p = b + k * r->sb[3]; for (long j = 0; j < n;) { const size_t vl = VL(n - j); __riscv_vse32_v_f32m4(py + j, __riscv_vle32_v_f32m4(p + j, vl), vl); j += (long)vl; } continue; }
      if (w == 3) { const char *p = (const char *)b + k * r->sb[3]; const long G = r->n[0]; const unsigned char *c = (const unsigned char *)p + (n / G * 2 + 63) / 64 * 64; const size_t vl = VL(64); const vuint8m1_t id = __riscv_vid_v_u8m1(64), from = __riscv_vsrl_vx_u8m1(id, 2, 64), by = __riscv_vsll_vx_u8m1(__riscv_vand_vx_u8m1(id, 3, 64), 1, 64);
        for (long j = 0; j < n; j += 64, c += 16) { const float s = (float)((const _Float16 *)p)[j / G]; const vuint8m1_t x = __riscv_vand_vx_u8m1(__riscv_vsrl_vv_u8m1(__riscv_vrgather_vv_u8m1(__riscv_vle8_v_u8m1(c, 16), from, 64), by, 64), 3, 64); __riscv_vse32_v_f32m4(py + j, __riscv_vfmul_vf_f32m4(__riscv_vfcvt_f_x_v_f32m4(__riscv_vsext_vf4_i32m4(__riscv_vreinterpret_v_u8m1_i8m1(__riscv_vsub_vx_u8m1(x, 2, 64)), vl), vl), s, vl), vl); } continue; }
      const char *p = (const char *)b + k * r->sb[3]; const float s = *(const float *)p; p += 4; for (long j = 0; j < n;) { const size_t vl = VL(n - j); const vint32m4_t q = w == 1 ? __riscv_vsext_vf4_i32m4(__riscv_vle8_v_i8m1((const signed char *)p + j, vl), vl) : __riscv_vsext_vf2_i32m4(__riscv_vle16_v_i16m2((const short *)p + j, vl), vl); __riscv_vse32_v_f32m4(py + j, __riscv_vfmul_vf_f32m4(__riscv_vfcvt_f_x_v_f32m4(q, vl), s, vl), vl); j += (long)vl; } }
    bytes = ((u64)(r->n[3] - 1) * (u64)r->sy[3] + (u64)n) * 4; }
  else if (op == G_ATTENTION) { attention(r, a, (const char *)b, (const char *)AT(r->more[0]), r->more[1] == 0xffffffffu ? 0 : AT(r->more[1]), AT(r->more[2]), y); bytes = ((u64)(r->n[0] - 1) * (u64)r->sy[0] + (u64)(r->n[1] - 1) * (u64)r->sy[1] + (u64)r->n[3]) * 4; }
  else if (op == G_DELTA) { delta(r, a, b, AT(r->more[0]), AT(r->more[1]), AT(r->more[2]), AT(r->more[3]), AT(r->more[4]), r->more[5] == 0xffffffffu ? 0 : AT(r->more[5]), y); bytes = 0; }
  else if (op == G_SUMS) { const long Kp = r->n[0], G = r->n[1], R = r->n[2], M = r->n[3]; float *to = y + M * Kp + G * M * R;
    for (long m = 0; m < M; ++m) { const float *px = a + m * r->sa[3]; float *py = y + m * Kp; for (long k = n; k < Kp; ++k) py[k] = 0.f;
      for (long g = 0; g < G; ++g) { const long k1 = (g + 1) * 128 < n ? (g + 1) * 128 : n; vfloat32m1_t t = __riscv_vfmv_v_f_f32m1(0.f, 1); for (long k = g * 128; k < k1;) { const size_t vl = VL(k1 - k); const V v = __riscv_vle32_v_f32m4(px + k, vl); __riscv_vse32_v_f32m4(py + k, v, vl); t = __riscv_vfredusum_vs_f32m4_f32m1(v, t, vl); k += (long)vl; }
        const float x = __riscv_vfmv_f_s_f32m1_f32(t) * (1.f / 64.f); float *pz = to + (g * M + m) * R; for (long j = 0; j < R;) { const size_t vl = VL(R - j); __riscv_vse32_v_f32m4(pz + j, __riscv_vfmv_v_f_f32m4(x, vl), vl); j += (long)vl; } } }
    bytes = (u64)(M * Kp + 2 * G * M * R) * 4; }
  else if (op == G_HADAMARD) { for (long i = 0; i < r->n[3]; ++i) hadamard(a + i * r->sa[3], y + i * r->sy[3], n); bytes = ((u64)(r->n[3] - 1) * (u64)r->sy[3] + (u64)n) * 4; }
  else if (op == G_LANES) { to_lanes(r, (const char *)a, b, (char *)y); bytes = 0; }
  else if (op == G_SOFTLANES) { softlanes(r, (float *)a, b, y); bytes = 0; }
  else if (op == G_GATHER) { gather(r, (float *)a, b, y); bytes = ((u64)(r->n[1] - 1) * (u64)r->sy[0] + (u64)(r->n[0] - 1) * (u64)r->sy[1] + (u64)n) * 4; }
  else if (op == G_TOPK) { for (long i = 0; i < r->n[3]; ++i) topk(a + i * r->sa[3], n, r->n[2], y + i * r->sy[3]); bytes = ((u64)(r->n[3] - 1) * (u64)r->sy[3] + (u64)r->n[2]) * 4; }
  else if (op == G_TURN) { turn(r, a, b, y); bytes = ((u64)(r->n[1] - 1) * (u64)r->sy[1] + (u64)(r->n[2] - 1) * (u64)r->sy[2] + (u64)n) * 4; }
  else if (op == G_PUT) { for (long i = 0; i < r->n[3]; ++i) { const long k = (long)b[i]; if (k < 0 || k > r->n[1]) continue; const float *pa = a + i * r->sa[3]; float qb[64], qmax = 0; const long qg = r->more[0] ? (long)r->more[1] : 0; const float qm = (float)((1 << (r->more[0] - 1)) - 1);   /* more[0] = bits, more[1] = values per scale: the row is rounded to whole numbers of that many bits times a scale, as a smaller cache would hold it (for trying out) */ char *py = (char *)y + k * r->sy[3] * (hy ? 2 : 4); for (long j = 0; j < n;) { size_t vl = VL(n - j); const float *src = pa + j;
      if (qg) { const long left = qg - j % qg; if (vl > (size_t)left) vl = (size_t)left; if (vl > 64) vl = 64; if (j % qg == 0) { qmax = 0; for (long c = j; c < j + qg && c < n; ++c) { const float x = pa[c] < 0 ? -pa[c] : pa[c]; if (x > qmax) qmax = x; } } const float m = qmax; const float d = m / qm, id = m > 0 ? qm / m : 0; for (size_t c = 0; c < vl; ++c) { float t = src[c] * id; long q = (long)(t < 0 ? t - .5f : t + .5f); if (q > (long)qm) q = (long)qm; if (q < -(long)qm - 1) q = -(long)qm - 1; qb[c] = (float)q * d; } src = qb; }
      const V v = __riscv_vle32_v_f32m4(src, vl); if (hy) __riscv_vse16_v_u16m2((unsigned short *)py + j, narrow(v, bf, vl), vl); else __riscv_vse32_v_f32m4((float *)py + j, v, vl); j += (long)vl; } flush(py, (u64)n * (hy ? 2 : 4)); } bytes = 0; }
  else if (op == G_COPY && (ha || hy)) { const long ea = ha ? 2 : 4, ey = hy ? 2 : 4; for (int k = 0; k < 5; ++k) bytes += (u64)(r->n[k] - 1) * (u64)r->sy[k] * (u64)ey; for (long i = 0; i < r->n[0]; ++i) for (long j = 0; j < r->n[1]; ++j) for (long k = 0; k < r->n[2]; ++k) for (long l = 0; l < r->n[3]; ++l) { const char *pa = (const char *)a + (i * r->sa[0] + j * r->sa[1] + k * r->sa[2] + l * r->sa[3]) * ea; char *py = (char *)y + (i * r->sy[0] + j * r->sy[1] + k * r->sy[2] + l * r->sy[3]) * ey;
      for (long m = 0; m < n;) { const size_t vl = VL(n - m); const long ta = r->sa[4], ty = r->sy[4]; const V v = ha ? wide(ta == 1 ? __riscv_vle16_v_u16m2((const unsigned short *)pa + m, vl) : __riscv_vlse16_v_u16m2((const unsigned short *)pa + m * ta, ta * 2, vl), bf, vl) : load((const float *)pa + m * ta, ta, vl); if (hy) { const U z = narrow(v, bf, vl); if (ty == 1) __riscv_vse16_v_u16m2((unsigned short *)py + m, z, vl); else __riscv_vsse16_v_u16m2((unsigned short *)py + m * ty, ty * 2, z, vl); } else if (ty == 1) __riscv_vse32_v_f32m4((float *)py + m, v, vl); else __riscv_vsse32_v_f32m4((float *)py + m * ty, ty * 4, v, vl); m += (long)vl; } } }
  else if (op == G_SPLAT8) { const size_t vl = __riscv_vsetvl_e32m1(8); for (long i = 0; i < r->n[3]; ++i) for (long j = 0; j < n; ++j) __riscv_vse32_v_f32m1(y + i * r->sy[3] + j * 8, __riscv_vfmv_v_f_f32m1(a[i * r->sa[3] + j * r->sa[4]] * b[0], vl), vl); bytes = ((u64)(r->n[3] - 1) * (u64)r->sy[3] + (u64)n * 8) * 4; }
  else {
    const size_t vm = __riscv_vsetvlmax_e32m4(); long i[4] = {0, 0, 0, 0}; const int one = op == G_MEAN || op == G_RMAX || op == G_ARGMAX; const long w = one ? 1 : n;
    for (int k = 0; k < 4; ++k) bytes += (u64)(r->n[k] - 1) * (u64)r->sy[k] * 4; const long ty = one || n == 1 ? 1 : r->sy[4]; bytes += (u64)(w - 1) * (u64)ty * 4;
    for (;;) {
      const float *pa = a, *pb = b; float *py = y; for (int k = 0; k < 4; ++k) { pa += i[k] * r->sa[k]; pb += i[k] * r->sb[k]; py += i[k] * r->sy[k]; }
      const long ta = r->sa[4], tb = r->sb[4]; V s = __riscv_vfmv_v_f_f32m4(0.f, vm); float mx = 0;
      if (op == G_SOFTMAX || op == G_RMAX || op == G_ARGMAX) { V m = __riscv_vfmv_v_f_f32m4(-3.4e38f, vm); for (long j = 0; j < n;) { const size_t vl = VL(n - j); m = __riscv_vfmax_vv_f32m4_tu(m, m, load(pa + j * ta, ta, vl), vl); j += (long)vl; }
        mx = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredmax_vs_f32m4_f32m1(m, __riscv_vfmv_v_f_f32m1(-3.4e38f, 1), vm)); }
      float r1 = 0; if (op == G_NORM) { V q = __riscv_vfmv_v_f_f32m4(0.f, vm); for (long j = 0; j < n;) { const size_t vl = VL(n - j); const V v = load(pa + j * ta, ta, vl); q = __riscv_vfmacc_vv_f32m4_tu(q, v, v, vl); j += (long)vl; } r1 = 1.f / __builtin_sqrtf(sum(q) / (float)n + *(const float *)&r->more[3]); }
      for (long j = 0; j < n;) { const size_t vl = VL(n - j); V v = load(pa + j * ta, ta, vl);
        if (op == G_RMAX) break;
        if (op == G_NORM) { v = __riscv_vfmul_vf_f32m4(v, r1, vl); if (r->more[0]) v = __riscv_vfmul_vv_f32m4(v, load(pb + j * tb, tb, vl), vl); }
        if (op == G_ARGMAX) { const long k = __riscv_vfirst_m_b8(__riscv_vmfeq_vf_f32m4_b8(v, mx, vl), vl); if (k >= 0) { py[0] = (float)(j + k); break; } j += (long)vl; continue; }
        if (op == G_WHERE) { __riscv_vse32_v_f32m4_m(__riscv_vmfne_vf_f32m4_b8(load(pb + j * tb, tb, vl), 0.f, vl), py + j, v, vl); j += (long)vl; continue; }
        if (op >= G_LT && op <= G_EQ) { const V u = load(pb + j * tb, tb, vl); const vbool8_t m = op == G_LT ? __riscv_vmflt_vv_f32m4_b8(v, u, vl) : op == G_LE ? __riscv_vmfle_vv_f32m4_b8(v, u, vl) : __riscv_vmfeq_vv_f32m4_b8(v, u, vl); v = __riscv_vfmerge_vfm_f32m4(SET(0.f), 1.f, m, vl); }
        else if (op == G_MAX || op == G_MIN) { V u = load(pb + j * tb, tb, vl); v = op == G_MAX ? __riscv_vfmax_vv_f32m4(v, u, vl) : __riscv_vfmin_vv_f32m4(v, u, vl); }
        else if (op >= G_ADD && op <= G_DIV) { V u = load(pb + j * tb, tb, vl); v = op == G_ADD ? __riscv_vfadd_vv_f32m4(v, u, vl) : op == G_SUB ? __riscv_vfsub_vv_f32m4(v, u, vl) : op == G_MUL ? __riscv_vfmul_vv_f32m4(v, u, vl) : __riscv_vfdiv_vv_f32m4(v, u, vl); }
        else if (op == G_SWIGLU) v = __riscv_vfdiv_vv_f32m4(__riscv_vfmul_vv_f32m4(v, load(pb + j * tb, tb, vl), vl), __riscv_vfadd_vf_f32m4(vexp(__riscv_vfneg_v_f32m4(v, vl), vl), 1.f, vl), vl);
        else if (op == G_RSQRT) v = __riscv_vfrdiv_vf_f32m4(__riscv_vfsqrt_v_f32m4(v, vl), 1.f, vl);
        else if (op == G_EXP) v = vexp(v, vl);
        else if (op == G_LOG) v = vlog(v, vl);
        else if (op == G_SIN || op == G_COS) v = vsin(v, op == G_COS, vl);
        else if (op == G_ERF) v = verf(v, vl);
        else if (op == G_ABS) v = __riscv_vfabs_v_f32m4(v, vl);
        else if (op == G_FLOOR) { const V q = __riscv_vfcvt_f_x_v_f32m4(__riscv_vfcvt_rtz_x_f_v_i32m4(v, vl), vl); v = __riscv_vfsub_vv_f32m4(q, __riscv_vfmerge_vfm_f32m4(SET(0.f), 1.f, __riscv_vmfgt_vv_f32m4_b8(q, v, vl), vl), vl); }   // for values below 2^31
        else if (op == G_SQRT) v = __riscv_vfsqrt_v_f32m4(v, vl);
        else if (op == G_TANH) v = __riscv_vfrsub_vf_f32m4(__riscv_vfrdiv_vf_f32m4(__riscv_vfadd_vf_f32m4(vexp(__riscv_vfadd_vv_f32m4(v, v, vl), vl), 1.f, vl), 2.f, vl), 1.f, vl);   // 1 - 2 / (e^2x + 1)
        else if (op == G_SIGMOID) v = __riscv_vfrdiv_vf_f32m4(__riscv_vfadd_vf_f32m4(vexp(__riscv_vfneg_v_f32m4(v, vl), vl), 1.f, vl), 1.f, vl);
        else if (op == G_SOFTMAX) v = vexp(__riscv_vfsub_vf_f32m4(v, mx, vl), vl);
        if (op == G_SOFTMAX || op == G_MEAN) s = __riscv_vfadd_vv_f32m4_tu(s, s, v, vl);
        if (!one) { if (ty == 1) __riscv_vse32_v_f32m4(py + j, v, vl); else __riscv_vsse32_v_f32m4(py + j * ty, ty * 4, v, vl); }
        j += (long)vl; }
      if (op == G_MEAN) py[0] = sum(s) / (float)n; if (op == G_RMAX) py[0] = mx;
      if (op == G_SOFTMAX) { const float q = 1.f / sum(s); for (long j = 0; j < n;) { const size_t vl = VL(n - j); __riscv_vse32_v_f32m4(py + j, __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(py + j, vl), q, vl), vl); j += (long)vl; } }
      int k = 3; while (k >= 0 && ++i[k] == r->n[k]) i[k--] = 0; if (k < 0) break;
    }
  }
  if (bytes) flush(y, bytes);
  if (r->log) { u64 c; __asm__ volatile("csrr %0, cycle" : "=r"(c)); u64 *l = (u64 *)(out + r->log); *l = c; flush(l, 8); }
}
