/* SPDX-License-Identifier: Apache-2.0
 * g6_kv.h — a chat memory kept as the weights of matrix blocks (4 bits, zero point 8), written one word at a time.
 * Plain C99 without a library, so the NPU's control core can use it too. The layout is the one of g6_gemm_pack.h:
 *   weights of a slice: pass (32 inputs) > core > tile > pair of inputs (16) > cell, one byte = inputs 2w (low half) and 2w + 1
 *   then the scales: tile > group of inputs > output of that tile, fp16
 * keys:   scores [rows][words] = q [rows][K] x keys;   a new word is one OUTPUT (g6_kv_put_output)
 * values: mix [rows][N] = p [rows][words] x values;    a new word is one INPUT  (g6_kv_put_input), its scale goes into p
 */
#ifndef G6_KV_H
#define G6_KV_H
#include "g6_gemm_plan.h"
static inline const g6_gemm_slice_t *g6_kv_slice(const g6_gemm_plan_t *p, uint32_t n) { for (uint32_t i = 0; i < p->nslices; ++i) if (n >= p->slices[i].col0 && n < p->slices[i].col0 + p->slices[i].N) return &p->slices[i]; return 0; }
/* output n: K_pad whole numbers -8..7 (inputs past K: 0) and one fp16 scale per group */
static inline int g6_kv_put_output(const g6_gemm_plan_t *p, unsigned char *dst, uint32_t n, const signed char *q, const unsigned short *scales) {
  const g6_gemm_slice_t *s = g6_kv_slice(p, n); if (!s || p->bits != 4) return -1;
  const uint32_t nl = n - s->col0, tile = nl / s->n_per_tile, j = nl % s->n_per_tile, core = j / s->cells, cell = j % s->cells;
  unsigned char *w = dst + s->p1_off + ((size_t)core * 16u + tile) * s->chunk_bytes + cell; const size_t pass = (size_t)s->cores * 16u * s->chunk_bytes;
  for (uint32_t pa = 0; pa < p->passes; ++pa, w += pass, q += 32) for (uint32_t r = 0; r < 16; ++r) w[r * s->cells] = (unsigned char)(((q[2 * r] + 8) & 15) | ((q[2 * r + 1] + 8) & 15) << 4);
  unsigned short *sc = (unsigned short *)(dst + s->p1_off + s->w_bytes + (size_t)tile * s->sc_tile_bytes); for (uint32_t g = 0; g < p->groups; ++g) sc[g * s->n_per_tile + j] = scales[g];
  return 0; }
/* input k: one whole number -8..7 for each of the N outputs */
static inline int g6_kv_put_input(const g6_gemm_plan_t *p, unsigned char *dst, uint32_t k, const signed char *q) {
  if (p->bits != 4 || k >= p->K_pad) return -1; const uint32_t pa = k / 32, r = (k % 32) / 2, sh = (k & 1) * 4;
  for (uint32_t i = 0; i < p->nslices; ++i) { const g6_gemm_slice_t *s = &p->slices[i]; const size_t pass = (size_t)s->cores * 16u * s->chunk_bytes;
    for (uint32_t tile = 0; tile < 16; ++tile) for (uint32_t core = 0; core < s->cores; ++core) { unsigned char *w = dst + s->p1_off + pa * pass + ((size_t)core * 16u + tile) * s->chunk_bytes + r * s->cells; const signed char *qq = q + s->col0 + tile * s->n_per_tile + core * s->cells;
      for (uint32_t c = 0; c < s->cells; ++c) { const uint32_t n = s->col0 + tile * s->n_per_tile + core * s->cells + c; const unsigned v = n < p->N ? (unsigned)(qq[c] + 8) & 15u : 8u; w[c] = (unsigned char)((w[c] & ~(15u << sh)) | v << sh); } } }
  return 0; }
/* all scales of a block = s (for values: the scale of a word is multiplied into p instead) */
static inline void g6_kv_scales(const g6_gemm_plan_t *p, unsigned char *dst, unsigned short s16) { for (uint32_t i = 0; i < p->nslices; ++i) { const g6_gemm_slice_t *s = &p->slices[i]; unsigned short *sc = (unsigned short *)(dst + s->p1_off + s->w_bytes); for (uint32_t t = 0; t < s->sc_total_bytes / 2; ++t) sc[t] = s16; } }
/* an empty memory: every weight 0 */
static inline void g6_kv_clear(const g6_gemm_plan_t *p, unsigned char *dst) { for (uint32_t i = 0; i < p->nslices; ++i) { const g6_gemm_slice_t *s = &p->slices[i]; unsigned char *w = dst + s->p1_off; for (size_t b = 0; b < s->w_bytes; ++b) w[b] = 0x88; for (size_t b = 0; b < s->sc_total_bytes; ++b) w[s->w_bytes + b] = 0; } }
#endif
