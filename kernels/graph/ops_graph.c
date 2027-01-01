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
void ops_run(const struct g_step *r, char *in0, char *out, char *p1, long *shift) {
#define AT(o) ((float *)(((o) >> 31 ? out : (o) >> 30 & 1 ? p1 : in0) + ((o) & 0x3fffffffu)))
  const float *a = AT(r->a), *b = AT(r->b); float *y = AT(r->y);
  if (r->op == G_AT) { long v = (long)*a; v = v < 0 ? 0 : v > r->n[1] ? r->n[1] : v; shift[r->n[0]] += v * r->n[2]; return; }
  y += shift[0]; a += shift[1]; b += shift[2]; shift[0] = shift[1] = shift[2] = 0; const int op = r->op; const long n = r->n[4]; u64 bytes = 4;
  if (op == G_FLUSH) { y = (float *)a; bytes = (u64)n * 4; }
  else if (op == G_BMM) { bmm(r, a, b, y); bytes = ((u64)(r->n[0] - 1) * (u64)r->sy[0] + (u64)(r->n[1] - 1) * (u64)r->sy[1] + (u64)(r->n[3] - 1) * (u64)r->sy[2] + 1) * 4; }
  else if (op == G_SOFTHEADS) { softheads(r, a, b, y); bytes = (u64)r->n[1] * (u64)r->n[2] * (u64)r->n[3] * 4; }
  else if (op == G_TAKE) { for (long i = 0; i < r->n[3]; ++i) { long k = (long)a[i * r->sa[3]]; k = k < 0 ? 0 : k > r->n[1] ? r->n[1] : k; float *py = y + i * r->sy[3]; const int w = r->n[2];
      if (!w) { const float *p = b + k * r->sb[3]; for (long j = 0; j < n;) { const size_t vl = VL(n - j); __riscv_vse32_v_f32m4(py + j, __riscv_vle32_v_f32m4(p + j, vl), vl); j += (long)vl; } continue; }
      const char *p = (const char *)b + k * r->sb[3]; const float s = *(const float *)p; p += 4; for (long j = 0; j < n;) { const size_t vl = VL(n - j); const vint32m4_t q = w == 1 ? __riscv_vsext_vf4_i32m4(__riscv_vle8_v_i8m1((const signed char *)p + j, vl), vl) : __riscv_vsext_vf2_i32m4(__riscv_vle16_v_i16m2((const short *)p + j, vl), vl); __riscv_vse32_v_f32m4(py + j, __riscv_vfmul_vf_f32m4(__riscv_vfcvt_f_x_v_f32m4(q, vl), s, vl), vl); j += (long)vl; } }
    bytes = ((u64)(r->n[3] - 1) * (u64)r->sy[3] + (u64)n) * 4; }
  else if (op == G_SPLAT8) { const size_t vl = __riscv_vsetvl_e32m1(8); for (long i = 0; i < r->n[3]; ++i) for (long j = 0; j < n; ++j) __riscv_vse32_v_f32m1(y + i * r->sy[3] + j * 8, __riscv_vfmv_v_f_f32m1(a[i * r->sa[3] + j * r->sa[4]] * b[0], vl), vl); bytes = ((u64)(r->n[3] - 1) * (u64)r->sy[3] + (u64)n * 8) * 4; }
  else {
    const size_t vm = __riscv_vsetvlmax_e32m4(); long i[4] = {0, 0, 0, 0}; const int one = op == G_MEAN || op == G_RMAX || op == G_ARGMAX; const long w = one ? 1 : n;
    for (int k = 0; k < 4; ++k) bytes += (u64)(r->n[k] - 1) * (u64)r->sy[k] * 4; bytes += (u64)(w - 1) * 4;
    for (;;) {
      const float *pa = a, *pb = b; float *py = y; for (int k = 0; k < 4; ++k) { pa += i[k] * r->sa[k]; pb += i[k] * r->sb[k]; py += i[k] * r->sy[k]; }
      const long ta = r->sa[4], tb = r->sb[4]; V s = __riscv_vfmv_v_f_f32m4(0.f, vm); float mx = 0;
      if (op == G_SOFTMAX || op == G_RMAX || op == G_ARGMAX) { V m = __riscv_vfmv_v_f_f32m4(-3.4e38f, vm); for (long j = 0; j < n;) { const size_t vl = VL(n - j); m = __riscv_vfmax_vv_f32m4_tu(m, m, load(pa + j * ta, ta, vl), vl); j += (long)vl; }
        mx = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredmax_vs_f32m4_f32m1(m, __riscv_vfmv_v_f_f32m1(-3.4e38f, 1), vm)); }
      for (long j = 0; j < n;) { const size_t vl = VL(n - j); V v = load(pa + j * ta, ta, vl);
        if (op == G_RMAX) break;
        if (op == G_ARGMAX) { const long k = __riscv_vfirst_m_b8(__riscv_vmfeq_vf_f32m4_b8(v, mx, vl), vl); if (k >= 0) { py[0] = (float)(j + k); break; } j += (long)vl; continue; }
        if (op == G_WHERE) { __riscv_vse32_v_f32m4_m(__riscv_vmfne_vf_f32m4_b8(load(pb + j * tb, tb, vl), 0.f, vl), py + j, v, vl); j += (long)vl; continue; }
        if (op >= G_LT && op <= G_EQ) { const V u = load(pb + j * tb, tb, vl); const vbool8_t m = op == G_LT ? __riscv_vmflt_vv_f32m4_b8(v, u, vl) : op == G_LE ? __riscv_vmfle_vv_f32m4_b8(v, u, vl) : __riscv_vmfeq_vv_f32m4_b8(v, u, vl); v = __riscv_vfmerge_vfm_f32m4(SET(0.f), 1.f, m, vl); }
        else if (op == G_MAX || op == G_MIN) { V u = load(pb + j * tb, tb, vl); v = op == G_MAX ? __riscv_vfmax_vv_f32m4(v, u, vl) : __riscv_vfmin_vv_f32m4(v, u, vl); }
        else if (op >= G_ADD && op <= G_DIV) { V u = load(pb + j * tb, tb, vl); v = op == G_ADD ? __riscv_vfadd_vv_f32m4(v, u, vl) : op == G_SUB ? __riscv_vfsub_vv_f32m4(v, u, vl) : op == G_MUL ? __riscv_vfmul_vv_f32m4(v, u, vl) : __riscv_vfdiv_vv_f32m4(v, u, vl); }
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
        if (!one) __riscv_vse32_v_f32m4(py + j, v, vl);
        j += (long)vl; }
      if (op == G_MEAN) py[0] = sum(s) / (float)n; if (op == G_RMAX) py[0] = mx;
      if (op == G_SOFTMAX) { const float q = 1.f / sum(s); for (long j = 0; j < n;) { const size_t vl = VL(n - j); __riscv_vse32_v_f32m4(py + j, __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(py + j, vl), q, vl), vl); j += (long)vl; } }
      int k = 3; while (k >= 0 && ++i[k] == r->n[k]) i[k--] = 0; if (k < 0) break;
    }
  }
  flush(y, bytes);
  if (r->log) { u64 c; __asm__ volatile("csrr %0, cycle" : "=r"(c)); u64 *l = (u64 *)(out + r->log); *l = c; flush(l, 8); }
}
