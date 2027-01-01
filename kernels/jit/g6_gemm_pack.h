/* SPDX-License-Identifier: Apache-2.0
 * g6_gemm_pack.h — Pure-C99 Tensor G6 general K x N weight quantizer, NEON+MT bit-packer & reference unpacker.
 * Supports:
 *   - g6_gemm_pack_f32()      : 4-bit symmetric (zp=8, MSE-opt) & 2-bit signed +/-s (zp=2, MSE-opt), NEON + pthreads
 *   - g6_gemm_pack_f32_grid() : fast 4-bit grid path (step = amax / 7, zero search), NEON + pthreads
 *   - g6_gemm_pack_q()        : pre-quantized int8 Q[N][K] + fp16 S[N] fast transpose bit-packer, NEON + pthreads
 *   - g6_gemm_unpack_f32()    : independent reference unpacker
 * Zero C++, zero Python. Matches pack.hpp's exact weight_pos() bit order for every slice.
 */
#ifndef G6_GEMM_PACK_H
#define G6_GEMM_PACK_H

#include "g6_gemm_plan.h"
#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define G6_HAVE_NEON 1
#else
#define G6_HAVE_NEON 0
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Row n of the outputs: K whole numbers and one fp16 scale per group of inputs. */
typedef void (*g6_gemm_row_fn)(void *user, uint32_t n, int8_t *q, uint16_t *scales);

static inline uint16_t g6_f32_to_f16(float x) {
    __fp16 h = (__fp16)x;
    uint16_t u;
    memcpy(&u, &h, 2);
    return u;
}

static inline float g6_f16_to_f32(uint16_t u) {
    __fp16 h;
    memcpy(&h, &u, 2);
    return (float)h;
}

/* Exact bit-element index inside slice weight buffer (matches Tensor_G6_runtime/kernels/expert/pack.hpp):
 *   pass (K / 32) > core > tile (0..15) > wide_row (0..15) > cell (0..cells-1) > input_pair (0..1)
 */
static inline size_t g6_slice_wpos(const g6_gemm_slice_t *s, uint32_t passes, uint32_t n_local, uint32_t k) {
    const uint32_t per  = s->cores * s->cells;
    const uint32_t tile = n_local / per;
    const uint32_t core = (n_local % per) / s->cells;
    const uint32_t cell = n_local % s->cells;
    const uint32_t two  = 2u * G6_GEMM_ROWS;
    (void)passes;
    return (((((size_t)(k / two) * s->cores + core) * 16u + tile) * G6_GEMM_ROWS + (k % two) / 2u) * s->cells + cell) * 2u + (k & 1u);
}

/* ---- NEON helpers ---- */
static inline float g6_row_amax(const float *row, uint32_t K) {
    uint32_t k = 0;
    float amax = 0.0f;
#if G6_HAVE_NEON
    float32x4_t m0 = vdupq_n_f32(0.0f), m1 = vdupq_n_f32(0.0f);
    float32x4_t m2 = vdupq_n_f32(0.0f), m3 = vdupq_n_f32(0.0f);
    for (; k + 16u <= K; k += 16u) {
        m0 = vmaxq_f32(m0, vabsq_f32(vld1q_f32(row + k + 0u)));
        m1 = vmaxq_f32(m1, vabsq_f32(vld1q_f32(row + k + 4u)));
        m2 = vmaxq_f32(m2, vabsq_f32(vld1q_f32(row + k + 8u)));
        m3 = vmaxq_f32(m3, vabsq_f32(vld1q_f32(row + k + 12u)));
    }
    m0 = vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3));
    amax = vmaxvq_f32(m0);
#endif
    for (; k < K; ++k) {
        float a = fabsf(row[k]);
        if (a > amax) amax = a;
    }
    return amax;
}

static inline void g6_row_stats(const float *row, uint32_t K, float *out_amax, float *out_s2) {
    uint32_t k = 0;
    float amax = 0.0f, s2 = 0.0f;
#if G6_HAVE_NEON
    float32x4_t m0 = vdupq_n_f32(0.0f), m1 = vdupq_n_f32(0.0f);
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
    for (; k + 8u <= K; k += 8u) {
        float32x4_t v0 = vld1q_f32(row + k + 0u);
        float32x4_t v1 = vld1q_f32(row + k + 4u);
        m0 = vmaxq_f32(m0, vabsq_f32(v0));
        m1 = vmaxq_f32(m1, vabsq_f32(v1));
        a0 = vfmaq_f32(a0, v0, v0);
        a1 = vfmaq_f32(a1, v1, v1);
    }
    amax = vmaxvq_f32(vmaxq_f32(m0, m1));
    s2 = vaddvq_f32(vaddq_f32(a0, a1));
#endif
    for (; k < K; ++k) {
        float v = row[k], a = fabsf(v);
        s2 += v * v;
        if (a > amax) amax = a;
    }
    *out_amax = amax;
    *out_s2 = s2;
}

/* One Lloyd-Max step over row[K] with integer clamp [qlo, qhi]. Returns num/den if den>0 else 0. */
static inline float g6_lloyd_step(const float *row, uint32_t K, float inv, int qlo, int qhi) {
    uint32_t k = 0;
    float num = 0.0f, den = 0.0f;
#if G6_HAVE_NEON
    const float32x4_t vinv = vdupq_n_f32(inv);
    const int32x4_t vlo = vdupq_n_s32(qlo), vhi = vdupq_n_s32(qhi);
    float32x4_t n0 = vdupq_n_f32(0.0f), n1 = vdupq_n_f32(0.0f);
    float32x4_t d0 = vdupq_n_f32(0.0f), d1 = vdupq_n_f32(0.0f);
    for (; k + 8u <= K; k += 8u) {
        float32x4_t x0 = vld1q_f32(row + k + 0u);
        float32x4_t x1 = vld1q_f32(row + k + 4u);
        int32x4_t q0 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(x0, vinv)), vlo), vhi);
        int32x4_t q1 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(x1, vinv)), vlo), vhi);
        float32x4_t fq0 = vcvtq_f32_s32(q0), fq1 = vcvtq_f32_s32(q1);
        n0 = vfmaq_f32(n0, x0, fq0);
        n1 = vfmaq_f32(n1, x1, fq1);
        d0 = vfmaq_f32(d0, fq0, fq0);
        d1 = vfmaq_f32(d1, fq1, fq1);
    }
    num = vaddvq_f32(vaddq_f32(n0, n1));
    den = vaddvq_f32(vaddq_f32(d0, d1));
#endif
    for (; k < K; ++k) {
        int q = (int)lrintf(row[k] * inv);
        if (q < qlo) q = qlo;
        if (q > qhi) q = qhi;
        num += row[k] * (float)q;
        den += (float)(q * q);
    }
    return (den > 0.0f) ? (num / den) : 0.0f;
}

static inline float g6_quant_err(const float *row, uint32_t K, float sf, int qlo, int qhi) {
    const float inv = 1.0f / sf;
    uint32_t k = 0;
    float err = 0.0f;
#if G6_HAVE_NEON
    const float32x4_t vinv = vdupq_n_f32(inv), vsf = vdupq_n_f32(sf);
    const int32x4_t vlo = vdupq_n_s32(qlo), vhi = vdupq_n_s32(qhi);
    float32x4_t e0 = vdupq_n_f32(0.0f), e1 = vdupq_n_f32(0.0f);
    for (; k + 8u <= K; k += 8u) {
        float32x4_t x0 = vld1q_f32(row + k + 0u);
        float32x4_t x1 = vld1q_f32(row + k + 4u);
        int32x4_t q0 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(x0, vinv)), vlo), vhi);
        int32x4_t q1 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(x1, vinv)), vlo), vhi);
        float32x4_t r0 = vfmsq_f32(x0, vcvtq_f32_s32(q0), vsf);
        float32x4_t r1 = vfmsq_f32(x1, vcvtq_f32_s32(q1), vsf);
        e0 = vfmaq_f32(e0, r0, r0);
        e1 = vfmaq_f32(e1, r1, r1);
    }
    err = vaddvq_f32(vaddq_f32(e0, e1));
#endif
    for (; k < K; ++k) {
        int q = (int)lrintf(row[k] * inv);
        if (q < qlo) q = qlo;
        if (q > qhi) q = qhi;
        float d = row[k] - (float)q * sf;
        err += d * d;
    }
    return err;
}

static inline void g6_quant_store_s8(const float *row, uint32_t K, float inv, int qlo, int qhi, int8_t *q_out) {
    uint32_t k = 0;
#if G6_HAVE_NEON
    const float32x4_t vinv = vdupq_n_f32(inv);
    const int32x4_t vlo = vdupq_n_s32(qlo), vhi = vdupq_n_s32(qhi);
    for (; k + 16u <= K; k += 16u) {
        int32x4_t a0 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(row + k +  0u), vinv)), vlo), vhi);
        int32x4_t a1 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(row + k +  4u), vinv)), vlo), vhi);
        int32x4_t a2 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(row + k +  8u), vinv)), vlo), vhi);
        int32x4_t a3 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(row + k + 12u), vinv)), vlo), vhi);
        int16x8_t b0 = vcombine_s16(vqmovn_s32(a0), vqmovn_s32(a1));
        int16x8_t b1 = vcombine_s16(vqmovn_s32(a2), vqmovn_s32(a3));
        vst1q_s8(q_out + k, vcombine_s8(vqmovn_s16(b0), vqmovn_s16(b1)));
    }
#endif
    for (; k < K; ++k) {
        int v = (int)lrintf(row[k] * inv);
        if (v < qlo) v = qlo;
        if (v > qhi) v = qhi;
        q_out[k] = (int8_t)v;
    }
}

/* Quantize one row directly into packed input pairs p_out[K_pad / 2]:
 *   bits==4: p_out[w] = code(2w) | (code(2w+1) << 4)
 *   bits==2: p_out[w] = code(2w) | (code(2w+1) << 2)   (low 4 bits used)
 */
static inline void g6_quant_store_pairs(const float *row, uint32_t K, uint32_t K_pad,
                                        float inv, uint32_t bits, uint8_t *p_out) {
    const uint32_t zp = (bits == 4u) ? 8u : 2u;
    const int qlo = -(int)zp, qhi = (int)((1u << bits) - 1u) - (int)zp;
    const uint8_t pad_pair = (uint8_t)(zp | (zp << bits));
    const uint32_t K_even = K & ~1u;
    uint32_t k = 0;

#if G6_HAVE_NEON
    const float32x4_t vinv = vdupq_n_f32(inv);
    const int32x4_t vlo = vdupq_n_s32(qlo), vhi = vdupq_n_s32(qhi), vzp = vdupq_n_s32((int)zp);
    for (; k + 16u <= K_even; k += 16u) {
        int32x4_t a0 = vaddq_s32(vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(row + k +  0u), vinv)), vlo), vhi), vzp);
        int32x4_t a1 = vaddq_s32(vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(row + k +  4u), vinv)), vlo), vhi), vzp);
        int32x4_t a2 = vaddq_s32(vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(row + k +  8u), vinv)), vlo), vhi), vzp);
        int32x4_t a3 = vaddq_s32(vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(row + k + 12u), vinv)), vlo), vhi), vzp);
        uint16x8_t u0 = vcombine_u16(vqmovun_s32(a0), vqmovun_s32(a1));
        uint16x8_t u1 = vcombine_u16(vqmovun_s32(a2), vqmovun_s32(a3));
        uint8x16_t c  = vcombine_u8(vqmovn_u16(u0), vqmovn_u16(u1));
        uint8x8_t even = vuzp1_u8(vget_low_u8(c), vget_high_u8(c));
        uint8x8_t odd  = vuzp2_u8(vget_low_u8(c), vget_high_u8(c));
        uint8x8_t packed = (bits == 4u) ? vorr_u8(even, vshl_n_u8(odd, 4))
                                        : vorr_u8(even, vshl_n_u8(odd, 2));
        vst1_u8(p_out + (k >> 1), packed);
    }
#endif
    for (; k < K_even; k += 2u) {
        int v0 = (int)lrintf(row[k + 0u] * inv); if (v0 < qlo) v0 = qlo; if (v0 > qhi) v0 = qhi;
        int v1 = (int)lrintf(row[k + 1u] * inv); if (v1 < qlo) v1 = qlo; if (v1 > qhi) v1 = qhi;
        p_out[k >> 1] = (uint8_t)((uint32_t)(v0 + (int)zp) | ((uint32_t)(v1 + (int)zp) << bits));
    }
    if (K & 1u) {
        int v0 = (int)lrintf(row[K - 1u] * inv); if (v0 < qlo) v0 = qlo; if (v0 > qhi) v0 = qhi;
        p_out[K >> 1] = (uint8_t)((uint32_t)(v0 + (int)zp) | (zp << bits));
        k = K + 1u;
    }
    if (k < K_pad) {
        memset(p_out + (k >> 1), pad_pair, (K_pad - k) >> 1);
    }
}

/* Convert pre-quantized int8 qrow[K] directly into packed input pairs p_out[K_pad / 2]. */
static inline void g6_q_to_pairs(const int8_t *qrow, uint32_t K, uint32_t K_pad, uint32_t bits, uint8_t *p_out) {
    if (bits == 1u) {   /* one bit per weight: the pair of inputs 2w, 2w + 1 in the low two bits */
        uint32_t w = 0; for (; 2u * w + 1u < K; ++w) p_out[w] = (uint8_t)(((qrow[2u * w] + 1) & 1) | (((qrow[2u * w + 1u] + 1) & 1) << 1));   /* q is -1 or 0, the code q + 1 */
        if (K & 1u) { p_out[w] = (uint8_t)(((qrow[K - 1u] + 1) & 1) | 2u); ++w; }
        if (2u * w < K_pad) memset(p_out + w, 3, (K_pad >> 1) - w);   /* code 1 = the value 0 */
        return;
    }
    const uint32_t zp = (bits == 4u) ? 8u : 2u;
    const uint8_t mask = (uint8_t)((1u << bits) - 1u);
    const uint8_t pad_pair = (uint8_t)(zp | (zp << bits));
    const uint32_t K_even = K & ~1u;
    uint32_t k = 0;

#if G6_HAVE_NEON
    const uint8x16_t vzp = vdupq_n_u8((uint8_t)zp);
    const uint8x16_t vmask = vdupq_n_u8(mask);
    for (; k + 16u <= K_even; k += 16u) {
        uint8x16_t c = vandq_u8(vaddq_u8(vreinterpretq_u8_s8(vld1q_s8(qrow + k)), vzp), vmask);
        uint8x8_t even = vuzp1_u8(vget_low_u8(c), vget_high_u8(c));
        uint8x8_t odd  = vuzp2_u8(vget_low_u8(c), vget_high_u8(c));
        uint8x8_t packed = (bits == 4u) ? vorr_u8(even, vshl_n_u8(odd, 4))
                                        : vorr_u8(even, vshl_n_u8(odd, 2));
        vst1_u8(p_out + (k >> 1), packed);
    }
#endif
    for (; k < K_even; k += 2u) {
        uint8_t c0 = (uint8_t)(qrow[k + 0u] + (int)zp) & mask;
        uint8_t c1 = (uint8_t)(qrow[k + 1u] + (int)zp) & mask;
        p_out[k >> 1] = (uint8_t)(c0 | (c1 << bits));
    }
    if (K & 1u) {
        uint8_t c0 = (uint8_t)(qrow[K - 1u] + (int)zp) & mask;
        p_out[K >> 1] = (uint8_t)(c0 | (zp << bits));
        k = K + 1u;
    }
    if (k < K_pad) {
        memset(p_out + (k >> 1), pad_pair, (K_pad - k) >> 1);
    }
}

/* ---- Per-row scale finders ---- */

/* Fast 4-bit grid scale (step = amax / 7.0f, zero search) */
static inline uint16_t g6_find_scale_i4_grid(const float *row, uint32_t K) {
    float amax = g6_row_amax(row, K);
    return (amax == 0.0f) ? 0u : g6_f32_to_f16(amax / 7.0f);
}

/* MSE-optimal 4-bit scale (q in [-8..+7]) */
static inline uint16_t g6_find_scale_i4(const float *row, uint32_t K) {
    float amax = g6_row_amax(row, K);
    if (amax == 0.0f) return 0u;
    static const float mults[4] = { 0.62f, 0.75f, 0.88f, 1.00f };
    float best_err = 1e38f;
    uint16_t best_sh = g6_f32_to_f16(amax / 7.0f);
    for (int mi = 0; mi < 4; ++mi) {
        float s = (amax / 7.0f) * mults[mi];
        for (int it = 0; it < 2; ++it) {
            float ns = g6_lloyd_step(row, K, 1.0f / s, -8, 7);
            if (fabsf(ns) < 1e-12f) break;
            s = ns;
        }
        uint16_t sh = g6_f32_to_f16(s);
        float sf = g6_f16_to_f32(sh);
        if (sf == 0.0f) continue;
        float err = g6_quant_err(row, K, sf, -8, 7);
        if (err < best_err) { best_err = err; best_sh = sh; }
    }
    return best_sh;
}

/* MSE-optimal signed +/-s 2-bit scale (zp=2 -> q in {-2,-1,0,+1}) */
static inline uint16_t g6_find_scale_i2(const float *row, uint32_t K) {
    float amax = 0.0f, s2 = 0.0f;
    g6_row_stats(row, K, &amax, &s2);
    if (amax == 0.0f) return 0u;
    const float rms = sqrtf(s2 / (float)K);
    float best_err = 1e38f;
    uint16_t best_sh = g6_f32_to_f16(rms);
    static const float mults[7] = { 0.45f, 0.65f, 0.85f, 1.05f, 1.30f, 1.60f, 2.00f };
    for (int sign = 1; sign >= -1; sign -= 2) {
        for (int mi = 0; mi < 7; ++mi) {
            float s = (float)sign * rms * mults[mi];
            for (int it = 0; it < 3; ++it) {
                float ns = g6_lloyd_step(row, K, 1.0f / s, -2, 1);
                if (fabsf(ns) < 1e-12f) break;
                s = ns;
            }
            uint16_t sh = g6_f32_to_f16(s);
            float sf = g6_f16_to_f32(sh);
            if (sf == 0.0f) continue;
            float err = g6_quant_err(row, K, sf, -2, 1);
            if (err < best_err) { best_err = err; best_sh = sh; }
        }
    }
    return best_sh;
}

/* Public single-row quantizers */
static inline void g6_quant_row_i4_grid(const float *row, uint32_t K, int8_t *q_out, uint16_t *sc_out) {
    uint16_t sh = g6_find_scale_i4_grid(row, K);
    float sf = g6_f16_to_f32(sh);
    if (sf == 0.0f) { memset(q_out, 0, K); *sc_out = 0; return; }
    g6_quant_store_s8(row, K, 1.0f / sf, -8, 7, q_out);
    *sc_out = sh;
}

static inline void g6_quant_row_i4(const float *row, uint32_t K, int8_t *q_out, uint16_t *sc_out) {
    uint16_t sh = g6_find_scale_i4(row, K);
    float sf = g6_f16_to_f32(sh);
    if (sf == 0.0f) { memset(q_out, 0, K); *sc_out = 0; return; }
    g6_quant_store_s8(row, K, 1.0f / sf, -8, 7, q_out);
    *sc_out = sh;
}

static inline void g6_quant_row_i2(const float *row, uint32_t K, int8_t *q_out, uint16_t *sc_out) {
    uint16_t sh = g6_find_scale_i2(row, K);
    float sf = g6_f16_to_f32(sh);
    if (sf == 0.0f) { memset(q_out, 0, K); *sc_out = 0; return; }
    g6_quant_store_s8(row, K, 1.0f / sf, -2, 1, q_out);
    *sc_out = sh;
}

/* ---- NEON 16x16 & 8x16 byte transposes for contiguous sequential wb writes ---- */
#if G6_HAVE_NEON
static inline void g6_transpose_16x16_u8(const uint8_t *src[16], uint8_t *dst, size_t dst_stride) {
    uint8x16_t r[16];
    for (int i = 0; i < 16; ++i) r[i] = vld1q_u8(src[i]);
    uint8x16_t a[16], b[16], c[16];
    for (int i = 0; i < 8; ++i) {
        a[2*i + 0] = vtrn1q_u8(r[2*i], r[2*i + 1]);
        a[2*i + 1] = vtrn2q_u8(r[2*i], r[2*i + 1]);
    }
    for (int i = 0; i < 4; ++i) {
        b[4*i + 0] = vreinterpretq_u8_u16(vtrn1q_u16(vreinterpretq_u16_u8(a[4*i + 0]), vreinterpretq_u16_u8(a[4*i + 2])));
        b[4*i + 2] = vreinterpretq_u8_u16(vtrn2q_u16(vreinterpretq_u16_u8(a[4*i + 0]), vreinterpretq_u16_u8(a[4*i + 2])));
        b[4*i + 1] = vreinterpretq_u8_u16(vtrn1q_u16(vreinterpretq_u16_u8(a[4*i + 1]), vreinterpretq_u16_u8(a[4*i + 3])));
        b[4*i + 3] = vreinterpretq_u8_u16(vtrn2q_u16(vreinterpretq_u16_u8(a[4*i + 1]), vreinterpretq_u16_u8(a[4*i + 3])));
    }
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 4; ++j) {
            c[8*i + j + 0] = vreinterpretq_u8_u32(vtrn1q_u32(vreinterpretq_u32_u8(b[8*i + j]), vreinterpretq_u32_u8(b[8*i + j + 4])));
            c[8*i + j + 4] = vreinterpretq_u8_u32(vtrn2q_u32(vreinterpretq_u32_u8(b[8*i + j]), vreinterpretq_u32_u8(b[8*i + j + 4])));
        }
    }
    for (int j = 0; j < 8; ++j) {
        uint8x16_t t0 = vreinterpretq_u8_u64(vtrn1q_u64(vreinterpretq_u64_u8(c[j]), vreinterpretq_u64_u8(c[j + 8])));
        uint8x16_t t1 = vreinterpretq_u8_u64(vtrn2q_u64(vreinterpretq_u64_u8(c[j]), vreinterpretq_u64_u8(c[j + 8])));
        vst1q_u8(dst + (size_t)(j + 0) * dst_stride, t0);
        vst1q_u8(dst + (size_t)(j + 8) * dst_stride, t1);
    }
}
#endif

/* Emit one (tile, core) block of `cells` pair-encoded rows into wb (100% disjoint per (tile, core)!).
 * pblk[cell * half_K + w] holds:
 *   bits==4: full byte c0 | (c1 << 4)
 *   bits==2: low nibble c0 | (c1 << 2)
 */
static inline void g6_emit_tc_block(const g6_gemm_plan_t *p, const g6_gemm_slice_t *s,
                                    uint32_t tile, uint32_t core, const uint8_t *pblk, uint8_t *wb) {
    const uint32_t half_K = p->K_pad >> 1;
    const uint32_t passes = p->passes;
    const uint32_t cells  = s->cells;
    const uint32_t ch     = s->chunk_bytes;
    const size_t   pass_stride = (size_t)s->cores * 16u * ch;
    uint8_t *out_base = wb + ((size_t)core * 16u + tile) * ch;
    uint8_t tmp[512]; /* <= 16 * 32 = 512 B (L1 resident, single sequential memcpy to DMA-BUF!) */

    if (p->bits == 4u) {
        for (uint32_t pa = 0; pa < passes; ++pa) {
            const uint32_t w0 = pa * 16u;
#if G6_HAVE_NEON
            const uint8_t *ptrs0[16];
            for (uint32_t c = 0; c < 16u; ++c) ptrs0[c] = pblk + (size_t)c * half_K + w0;
            g6_transpose_16x16_u8(ptrs0, tmp, cells);
            if (cells == 32u) {
                const uint8_t *ptrs1[16];
                for (uint32_t c = 0; c < 16u; ++c) ptrs1[c] = pblk + (size_t)(c + 16u) * half_K + w0;
                g6_transpose_16x16_u8(ptrs1, tmp + 16u, cells);
            }
#else
            for (uint32_t wr = 0; wr < 16u; ++wr) {
                for (uint32_t c = 0; c < cells; ++c) tmp[wr * cells + c] = pblk[(size_t)c * half_K + w0 + wr];
            }
#endif
            memcpy(out_base + (size_t)pa * pass_stride, tmp, ch);
        }
    } else if (p->bits == 1u) {
        /* 1-bit: four adjacent cells share a byte, cell 4j + i in bits 2i and 2i + 1 -> cells/4 bytes per wide row */
        const uint32_t quarter = cells >> 2; /* 4 or 8 */
        for (uint32_t pa = 0; pa < passes; ++pa) {
            const uint32_t w0 = pa * 16u;
            for (uint32_t wr = 0; wr < 16u; ++wr) {
                for (uint32_t j = 0; j < quarter; ++j) {
                    const uint8_t *c = pblk + (size_t)(4u * j) * half_K + w0 + wr;
                    tmp[wr * quarter + j] = (uint8_t)((c[0] & 3u) | ((c[half_K] & 3u) << 2) | ((c[2u * half_K] & 3u) << 4) | ((c[3u * half_K] & 3u) << 6));
                }
            }
            memcpy(out_base + (size_t)pa * pass_stride, tmp, ch);
        }
    } else {
        /* 2-bit: combine pairs of adjacent cells (2*j, 2*j+1) -> cells/2 bytes per wide row */
        const uint32_t half_c = cells >> 1; /* 8 or 16 */
        uint8_t c2[16][16];
        for (uint32_t pa = 0; pa < passes; ++pa) {
            const uint32_t w0 = pa * 16u;
#if G6_HAVE_NEON
            for (uint32_t j = 0; j < half_c; ++j) {
                uint8x16_t lo = vld1q_u8(pblk + (size_t)(2u * j + 0u) * half_K + w0);
                uint8x16_t hi = vld1q_u8(pblk + (size_t)(2u * j + 1u) * half_K + w0);
                vst1q_u8(c2[j], vorrq_u8(lo, vshlq_n_u8(hi, 4)));
            }
            if (half_c == 16u) {
                const uint8_t *ptrs[16];
                for (uint32_t j = 0; j < 16u; ++j) ptrs[j] = c2[j];
                g6_transpose_16x16_u8(ptrs, tmp, 16u);
            } else {
                for (uint32_t wr = 0; wr < 16u; ++wr) {
                    for (uint32_t j = 0; j < half_c; ++j) tmp[wr * half_c + j] = c2[j][wr];
                }
            }
#else
            for (uint32_t wr = 0; wr < 16u; ++wr) {
                for (uint32_t j = 0; j < half_c; ++j) {
                    uint8_t lo = pblk[(size_t)(2u * j + 0u) * half_K + w0 + wr];
                    uint8_t hi = pblk[(size_t)(2u * j + 1u) * half_K + w0 + wr];
                    tmp[wr * half_c + j] = (uint8_t)(lo | (hi << 4));
                }
            }
#endif
            memcpy(out_base + (size_t)pa * pass_stride, tmp, ch);
        }
    }
}

/* ---- Multi-threaded pack engine (mode: 0=f32 MSE-opt, 1=f32 4-bit grid, 2=pre-quantized Q/S) ---- */
typedef struct {
    const g6_gemm_plan_t *p;
    const float *W;
    const int8_t *Q;
    const uint16_t *S;
    uint8_t *dst;
    int mode;
    uint32_t ntasks; /* nslices * 16 (one task = one (slice, tile) -> 100% cache-line disjoint in wb & scb!) */
    uint32_t tid, nthr;
    g6_gemm_row_fn row; void *user; /* mode 3: the host gives one output row at a time */
} g6_pack_worker_t;

static void g6_pack_one_tile(const g6_pack_worker_t *w, uint32_t task_idx, uint8_t *pblk) {
    const g6_gemm_plan_t *p = w->p;
    const uint32_t si   = task_idx >> 4;
    const uint32_t tile = task_idx & 15u;
    const g6_gemm_slice_t *s = &p->slices[si];
    uint8_t *wb  = w->dst + s->p1_off;
    uint8_t *scb = wb + s->w_bytes;
    uint16_t *tdst = (uint16_t *)(scb + (size_t)tile * s->sc_tile_bytes);
    const uint32_t half_K = p->K_pad >> 1;
    const uint8_t pad_pair = (uint8_t)(p->zp | (p->zp << p->bits));
    int8_t *qr = w->mode == 3 ? (int8_t *)malloc((size_t)p->K_pad + 64u) : NULL;
    uint16_t *sr = w->mode == 3 ? (uint16_t *)malloc((size_t)p->groups * 2u + 64u) : NULL;
    if (w->mode == 3 && (!qr || !sr)) abort();

    /* Zero any trailing scale padding in this tile's 64B-aligned scale slot */
    const uint32_t two = p->bits == 1u ? p->groups * s->n_per_tile : 0u;   /* 1 bit: where the second set of scales starts, 0 = there is none */
    uint32_t sc_valid_bytes = s->n_per_tile * 2u * p->groups * (two ? 2u : 1u);
    if (sc_valid_bytes < s->sc_tile_bytes) {
        memset((uint8_t *)tdst + sc_valid_bytes, 0, s->sc_tile_bytes - sc_valid_bytes);
    }

    for (uint32_t core = 0; core < s->cores; ++core) {
        for (uint32_t cell = 0; cell < s->cells; ++cell) {
            const uint32_t j  = core * s->cells + cell;
            const uint32_t nl = tile * s->n_per_tile + j;
            const uint32_t ng = s->col0 + nl;
            uint8_t *prow = pblk + (size_t)cell * half_K;

            if (ng >= p->N) {
                for (uint32_t g = 0; g < p->groups; ++g) { tdst[g * s->n_per_tile + j] = 0u; if (two) tdst[two + g * s->n_per_tile + j] = 0u; }
                memset(prow, pad_pair, half_K);
            } else if (w->mode == 2) {
                for (uint32_t g = 0; g < p->groups; ++g) { const uint16_t sv = w->S[(size_t)ng * p->groups + g]; if (two) { tdst[g * s->n_per_tile + j] = g6_f32_to_f16(2.0f * g6_f16_to_f32(sv)); tdst[two + g * s->n_per_tile + j] = sv; } else tdst[g * s->n_per_tile + j] = sv; }
                g6_q_to_pairs(w->Q + (size_t)ng * p->K, p->K, p->K_pad, p->bits, prow);
            } else if (w->mode == 3) {
                w->row(w->user, ng, qr, sr);
                for (uint32_t g = 0; g < p->groups; ++g) { if (two) { tdst[g * s->n_per_tile + j] = g6_f32_to_f16(2.0f * g6_f16_to_f32(sr[g])); tdst[two + g * s->n_per_tile + j] = sr[g]; } else tdst[g * s->n_per_tile + j] = sr[g]; }
                g6_q_to_pairs(qr, p->K, p->K_pad, p->bits, prow);
            } else {
                const float *wrow = w->W + (size_t)ng * p->K;
                uint16_t sh;
                if (w->mode == 1)      sh = g6_find_scale_i4_grid(wrow, p->K);
                else if (p->bits == 4) sh = g6_find_scale_i4(wrow, p->K);
                else                   sh = g6_find_scale_i2(wrow, p->K);
                tdst[j] = sh;
                float sf = g6_f16_to_f32(sh);
                if (sf == 0.0f) {
                    memset(prow, pad_pair, half_K);
                } else {
                    g6_quant_store_pairs(wrow, p->K, p->K_pad, 1.0f / sf, p->bits, prow);
                }
            }
        }
        g6_emit_tc_block(p, s, tile, core, pblk, wb);
    }
    free(qr);
    free(sr);
}

static void *g6_pack_thread(void *arg) {
    const g6_pack_worker_t *w = (const g6_pack_worker_t *)arg;
    const size_t pblk_bytes = 32u * (size_t)(w->p->K_pad >> 1);
    uint8_t *pblk = (uint8_t *)malloc(pblk_bytes);
    if (!pblk) return NULL;
    for (uint32_t idx = w->tid; idx < w->ntasks; idx += w->nthr) {
        g6_pack_one_tile(w, idx, pblk);
    }
    free(pblk);
    return NULL;
}

static inline void g6_gemm_pack_dispatch_rows(const g6_gemm_plan_t *p, const float *W,
                                         const int8_t *Q, const uint16_t *S,
                                         uint8_t *dst, int mode, g6_gemm_row_fn row, void *user) {
    const uint32_t ntasks = p->nslices * 16u;
    const uint64_t elems  = (uint64_t)p->N * (uint64_t)p->K;
    uint32_t nthr = (elems >= 262144ULL) ? 6u : 1u;
    if (nthr > ntasks) nthr = ntasks;

    if (nthr <= 1u) {
        g6_pack_worker_t w = { p, W, Q, S, dst, mode, ntasks, 0u, 1u, row, user };
        g6_pack_thread(&w);
        return;
    }

    pthread_t th[8];
    g6_pack_worker_t args[8];
    for (uint32_t t = 0; t < nthr; ++t) {
        args[t] = (g6_pack_worker_t){ p, W, Q, S, dst, mode, ntasks, t, nthr, row, user };
        if (t > 0) pthread_create(&th[t], NULL, g6_pack_thread, &args[t]);
    }
    g6_pack_thread(&args[0]);
    for (uint32_t t = 1; t < nthr; ++t) pthread_join(th[t], NULL);
}

static inline void g6_gemm_pack_dispatch(const g6_gemm_plan_t *p, const float *W, const int8_t *Q, const uint16_t *S, uint8_t *dst, int mode) { g6_gemm_pack_dispatch_rows(p, W, Q, S, dst, mode, NULL, NULL); }

/* The same as g6_gemm_pack_q with rows that the host makes one by one (called from several threads), so the matrix is never in memory unpacked. */
static inline void g6_gemm_pack_rows(const g6_gemm_plan_t *p, g6_gemm_row_fn row, void *user, uint8_t *dst) { g6_gemm_pack_dispatch_rows(p, NULL, NULL, NULL, dst, 3, row, user); }

/* Pack pre-quantized row-major int8 weights Q[N][K] and fp16 scales S[N][groups] (one per row without blocks) into dst (size p->total_w_bytes). */
static inline void g6_gemm_pack_q(const g6_gemm_plan_t *p, const int8_t *Q, const uint16_t *S, uint8_t *dst) {
    g6_gemm_pack_dispatch(p, NULL, Q, S, dst, 2);
}

/* Quantize (MSE-opt 4-bit / signed +/-s 2-bit) + pack row-major float W[N][K] into dst (size p->total_w_bytes).
 * scratch_q is kept for API compatibility and may be NULL.
 */
static inline void g6_gemm_pack_f32(const g6_gemm_plan_t *p, const float *W, uint8_t *dst, int8_t *scratch_q) {
    (void)scratch_q;
    g6_gemm_pack_dispatch(p, W, NULL, NULL, dst, 0);
}

/* Fast path for weights already on a 4-bit grid (step = amax / 7, zero MSE search).
 * Falls back to MSE-opt for 2-bit if called with bits == 2.
 */
static inline void g6_gemm_pack_f32_grid(const g6_gemm_plan_t *p, const float *W, uint8_t *dst) {
    g6_gemm_pack_dispatch(p, W, NULL, NULL, dst, (p->bits == 4u) ? 1 : 0);
}

/* Independent reference unpacker: decodes packed buffer back to W_out[N_pad][K_pad] f32. */
static inline void g6_gemm_unpack_f32(const g6_gemm_plan_t *p, const uint8_t *packed, float *W_out) {
    const uint32_t per_byte = 8u / p->bits;
    const uint8_t  mask = (uint8_t)((1u << p->bits) - 1u);
    const int zp = (int)p->zp;

    for (uint32_t si = 0; si < p->nslices; ++si) {
        const g6_gemm_slice_t *s = &p->slices[si];
        const uint8_t *wb  = packed + s->p1_off;
        const uint8_t *scb = wb + s->w_bytes;

        for (uint32_t t = 0; t < 16u; ++t) {
            const uint16_t *tsrc = (const uint16_t *)(scb + (size_t)t * s->sc_tile_bytes);
            for (uint32_t j = 0; j < s->n_per_tile; ++j) {
                uint32_t nl = t * s->n_per_tile + j;
                uint32_t ng = s->col0 + nl;
                float *dst_row = W_out + (size_t)ng * p->K_pad;
                for (uint32_t k = 0; k < p->K_pad; ++k) {
                    size_t at = g6_slice_wpos(s, p->passes, nl, k);
                    uint8_t code = (wb[at / per_byte] >> ((at % per_byte) * p->bits)) & mask;
                    if (p->bits == 1u) dst_row[k] = k < p->K ? (float)(2 * ((int)code - zp) + 1) * g6_f16_to_f32(tsrc[(p->groups + k / p->group) * s->n_per_tile + j]) : 0.0f;   /* what the model means: -1 or +1 times the scale; nothing for inputs that are padding */
                    else dst_row[k] = (float)((int)code - zp) * g6_f16_to_f32(tsrc[(k / p->group) * s->n_per_tile + j]);
                }
            }
        }
    }
}

#ifdef __cplusplus
}
#endif

#endif /* G6_GEMM_PACK_H */
