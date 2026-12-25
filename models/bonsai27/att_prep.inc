// Attention prep / post on the CPU, bit-identical to the plain loops (rmsnorm_w, rope tables, hrot, q4row, expf gate), checked by prep/bench.c.
// Same operations in the same order per accumulator, so no result changes: only independent chains run side by side.
#include <arm_neon.h>
static void fwht256_v(float *x) {                                // = fwht256: a+b / a-b butterflies, lengths 1..128
  for (int i = 0; i < AHD; i += 8) {                             // len 1, 2
    float32x4_t v = vld1q_f32(x + i), w = vld1q_f32(x + i + 4), e = vuzp1q_f32(v, w), o = vuzp2q_f32(v, w), s = vaddq_f32(e, o), d = vsubq_f32(e, o);
    v = vzip1q_f32(s, d); w = vzip2q_f32(s, d);
    float32x4_t a = vreinterpretq_f32_f64(vzip1q_f64(vreinterpretq_f64_f32(v), vreinterpretq_f64_f32(w))), b = vreinterpretq_f32_f64(vzip2q_f64(vreinterpretq_f64_f32(v), vreinterpretq_f64_f32(w)));
    s = vaddq_f32(a, b); d = vsubq_f32(a, b);
    vst1q_f32(x + i, vreinterpretq_f32_f64(vzip1q_f64(vreinterpretq_f64_f32(s), vreinterpretq_f64_f32(d))));
    vst1q_f32(x + i + 4, vreinterpretq_f32_f64(vzip2q_f64(vreinterpretq_f64_f32(s), vreinterpretq_f64_f32(d))));
  }
  for (int len = 4; len < AHD; len <<= 2) {                      // len 4+8, 16+32, 64+128: two stages per pass
    for (int i = 0; i < AHD; i += len << 2) for (int j = i; j < i + len; j += 4) {
      float32x4_t a = vld1q_f32(x + j), b = vld1q_f32(x + j + len), c = vld1q_f32(x + j + 2 * len), d = vld1q_f32(x + j + 3 * len);
      float32x4_t p = vaddq_f32(a, b), q = vsubq_f32(a, b), r = vaddq_f32(c, d), s = vsubq_f32(c, d);
      vst1q_f32(x + j, vaddq_f32(p, r)); vst1q_f32(x + j + len, vaddq_f32(q, s)); vst1q_f32(x + j + 2 * len, vsubq_f32(p, r)); vst1q_f32(x + j + 3 * len, vsubq_f32(q, s));
    }
  }
}
static void hrot_v(float *x, float post) {                       // hrot, then * post (1 or 1/16: both powers of two, exact together)
  for (int i = 0; i < AHD; ++i) x[i] *= g_hs[i];
  fwht256_v(x); post *= 1.0f / 16; for (int i = 0; i < AHD; ++i) x[i] *= post;
}
static void norms4(float *x[4], const float *w) {                // rmsnorm_w on 4 rows: four independent sums run side by side
  float s0 = 0, s1 = 0, s2 = 0, s3 = 0; const float *a = x[0], *b = x[1], *c = x[2], *d = x[3];
  for (int i = 0; i < AHD; ++i) { s0 += a[i] * a[i]; s1 += b[i] * b[i]; s2 += c[i] * c[i]; s3 += d[i] * d[i]; }
  const float s[4] = { s0, s1, s2, s3 };
  for (int k = 0; k < 4; ++k) { const float r = 1.0f / sqrtf(s[k] / AHD + EPS); float *y = x[k]; for (int i = 0; i < AHD; ++i) y[i] *= r * w[i]; }
}
static void rope_tab(int pos, const float **cs, const float **sn) {   // one cos/sin table per position, shared by all layers and heads
  static float C[8][NROT / 2], N[8][NROT / 2], F[NROT / 2]; static int P[8] = { -1, -1, -1, -1, -1, -1, -1, -1 }, init;
  if (!init) { for (int i = 0; i < NROT / 2; ++i) F[i] = powf(ROPE_BASE, -2.0f * i / NROT); init = 1; }
  const int k = pos & 7;
  if (P[k] != pos) { for (int i = 0; i < NROT / 2; ++i) { const float th = pos * F[i]; C[k][i] = cosf(th); N[k][i] = sinf(th); } P[k] = pos; }
  *cs = C[k]; *sn = N[k];
}
static void rope_tab_row(int row, const float **cs, const float **sn) {   // the table of a row: text = the table of its position, picture rows = mixed angles (kept per row of the running chunk)
  static float C[8][NROT / 2], N[8][NROT / 2]; static int P[8][3]; int p[3];
  if (!g_npic) { rope_tab(row, cs, sn); return; }
  if (!row_pos(row, p)) { rope_tab(p[0], cs, sn); return; }
  const int k = row & 7; if (P[k][0] != p[0] || P[k][1] != p[1] || P[k][2] != p[2] || (!p[0] && !p[1] && !p[2])) { rope_row(row, C[k], N[k]); memcpy(P[k], p, sizeof p); }
  *cs = C[k]; *sn = N[k];
}
static void q4row_v(const float *x, uint8_t *codes, float *scale) {   // = q4row: the five clip candidates are summed in parallel lanes
  float32x4_t am = vdupq_n_f32(0); for (int i = 0; i < AHD; i += 4) am = vmaxnmq_f32(am, vabsq_f32(vld1q_f32(x + i)));
  const float amax = vmaxnmvq_f32(am); static const float F[8] = { 1.0f, 0.9f, 0.8f, 0.7f, 0.6f, 1.0f, 1.0f, 1.0f }; float best = INFINITY, bs = 0;
  if (amax > 0) {
    float sc[8], iv[8], e[8]; for (int f = 0; f < 8; ++f) { sc[f] = amax * F[f] / 7; iv[f] = 1 / sc[f]; }
    const float32x4_t s0 = vld1q_f32(sc), i0 = vld1q_f32(iv), lo = vdupq_n_f32(-8), hi = vdupq_n_f32(7); const float32x2_t s1 = vld1_f32(sc + 4), i1 = vld1_f32(iv + 4);
    float32x4_t e0 = vdupq_n_f32(0); float32x2_t e1 = vdup_n_f32(0);
    for (int i = 0; i < AHD; ++i) {
      const float32x4_t v = vdupq_n_f32(x[i]); const float32x2_t u = vget_low_f32(v);
      const float32x4_t c = vminnmq_f32(vmaxnmq_f32(vrndxq_f32(vmulq_f32(v, i0)), lo), hi), d = vfmaq_f32(vnegq_f32(v), c, s0); e0 = vfmaq_f32(e0, d, d);
      const float32x2_t g = vminnm_f32(vmaxnm_f32(vrndx_f32(vmul_f32(u, i1)), vget_low_f32(lo)), vget_low_f32(hi)), h = vfma_f32(vneg_f32(u), g, s1); e1 = vfma_f32(e1, h, h);
    }
    vst1q_f32(e, e0); vst1_f32(e + 4, e1);
    for (int f = 0; f < 5; ++f) if (e[f] < best) { best = e[f]; bs = sc[f]; }
  }
  const float32x4_t inv = vdupq_n_f32(bs > 0 ? 1 / bs : 0), lo = vdupq_n_f32(-8), hi = vdupq_n_f32(7);
  for (int i = 0; i < AHD; i += 16) {
    int32x4_t c[4]; for (int k = 0; k < 4; ++k) c[k] = vcvtq_s32_f32(vminnmq_f32(vmaxnmq_f32(vrndxq_f32(vmulq_f32(vld1q_f32(x + i + 4 * k), inv)), lo), hi));
    const int8x16_t b = vaddq_s8(vcombine_s8(vmovn_s16(vcombine_s16(vmovn_s32(c[0]), vmovn_s32(c[1]))), vmovn_s16(vcombine_s16(vmovn_s32(c[2]), vmovn_s32(c[3])))), vdupq_n_s8(8));
    const uint8x16_t ub = vreinterpretq_u8_s8(b); vst1_u8(codes + i / 2, vorr_u8(vget_low_u8(vuzp1q_u8(ub, ub)), vshl_n_u8(vget_low_u8(vuzp2q_u8(ub, ub)), 4)));
  }
  *scale = bs;
}
// expf in double precision with a 32-entry 2^(i/32) table (the algorithm the C library uses), two doubles per lane pair; bench.c compares all floats in range
static uint64_t g_e2t[32];
static void expf_init(void) { for (int i = 0; i < 32; ++i) { double t = (double)exp2l((long double)i / 32); uint64_t u; memcpy(&u, &t, 8); g_e2t[i] = u - ((uint64_t)i << 47); } }
static inline float32x2_t expf_2(float32x2_t x) {
  const float64x2_t xd = vcvt_f64_f32(x), z = vmulq_n_f64(xd, 0x1.71547652b82fep+0 * 32), kd = vrndaq_f64(z); const int64x2_t ki = vcvtaq_s64_f64(z);
  const float64x2_t r = vsubq_f64(z, kd), r2 = vmulq_f64(r, r); const uint64x2_t k = vreinterpretq_u64_s64(ki);
  const uint64x2_t t = vcombine_u64(vcreate_u64(g_e2t[vgetq_lane_u64(k, 0) & 31]), vcreate_u64(g_e2t[vgetq_lane_u64(k, 1) & 31]));
  const float64x2_t s = vreinterpretq_f64_u64(vaddq_u64(t, vshlq_n_u64(k, 47)));
  const float64x2_t p = vfmaq_n_f64(vdupq_n_f64(0x1.ebfce50fac4f3p-3 / 32 / 32), r, 0x1.c6af84b912394p-5 / 32 / 32 / 32), q = vfmaq_n_f64(vdupq_n_f64(1.0), r, 0x1.62e42ff0c52d6p-1 / 32);
  return vcvt_f32_f64(vmulq_f64(vfmaq_f64(q, p, r2), s));
}
static void gate_v(float *dst, const float *o, const float *gate) {   // dst = o / (1 + expf(-gate)); |gate| >= 86 takes the library call
  const float32x4_t one = vdupq_n_f32(1.0f), lim = vdupq_n_f32(86.0f);
  for (int i = 0; i < AHD; i += 4) {
    const float32x4_t g = vld1q_f32(gate + i);
    if (vminvq_u32(vcaltq_f32(g, lim)) == 0) { for (int k = i; k < i + 4; ++k) dst[k] = o[k] / (1.0f + expf(-gate[k])); continue; }
    const float32x4_t n = vnegq_f32(g); vst1q_f32(dst + i, vdivq_f32(vld1q_f32(o + i), vaddq_f32(one, vcombine_f32(expf_2(vget_low_f32(n)), expf_2(vget_high_f32(n))))));
  }
}
