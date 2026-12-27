// npu_g6_pack.c — pack weights into the p1 (weights + scales) layout of NPU template programs, so the runtime needs
// no compiler: decoded from beta-SDK compiles by probe weights and checked byte-identical against the compiler.
#include "npu_g6.h"
#include <stdint.h>
#include <string.h>

// int8 per-channel FC (template: x int8 [1,R,K] nominal scale sx → FC int8 [N,K] per-channel s → float32 [1,R,N]).
// Layout: U = ceil(N/512) units of 512 rows; 32-row blocks dealt round-robin (block b → unit b % U, local block b / U);
// each unit is cut into K/C column chunks; a chunk = f32 (s[n] * sx) for the unit's 512 local rows, then C/4 groups of
// 4 columns, each 512 rows × 4 bytes (q + 128). Pad rows: weight bytes 0, scale 0. C = 64 for K=2048, 112 for K=7168.
size_t g6_pack_i8_size(int N, int K, int C) {
  size_t U = (size_t)(N + 511) / 512; return U * (size_t)(K / C) * 512u * (size_t)(4 + C);
}
int g6_pack_i8(void *dst, const int8_t *q, const float *s, int N, int K, int C, float sx) {
  if (K % C || C % 4) return -1;
  const int U = (N + 511) / 512, nch = K / C; uint8_t *o = (uint8_t *)dst; memset(o, 0, g6_pack_i8_size(N, K, C));
  const size_t unit_bytes = (size_t)nch * 512 * (4 + C), chunk_bytes = (size_t)512 * (4 + C);
  for (int n = 0; n < N; ++n) {
    const int b = n / 32, u = b % U, l = (b / U) * 32 + n % 32;   // unit, local row
    const float sc = s[n] * sx; const int8_t *qr = q + (size_t)n * K;
    for (int c = 0; c < nch; ++c) {
      uint8_t *ch = o + (size_t)u * unit_bytes + (size_t)c * chunk_bytes;
      memcpy(ch + (size_t)l * 4, &sc, 4);
      uint8_t *w = ch + 512 * 4; const int8_t *qc = qr + (size_t)c * C;
      for (int g = 0; g < C / 4; ++g) {
        uint8_t *d = w + ((size_t)g * 512 + l) * 4;
        d[0] = (uint8_t)(qc[4 * g] + 128); d[1] = (uint8_t)(qc[4 * g + 1] + 128); d[2] = (uint8_t)(qc[4 * g + 2] + 128); d[3] = (uint8_t)(qc[4 * g + 3] + 128);
      }
    }
  }
  return 0;
}
// per-channel int8 quantization of float rows: s[n] = max|w[n,:]| / 127 (1 for all-zero rows), q = round(w / s)
void g6_quant_i8_rows(const float *w, int N, int K, int8_t *q, float *s) {
  for (int n = 0; n < N; ++n) {
    const float *r = w + (size_t)n * K; float m = 0; for (int k = 0; k < K; ++k) { float a = r[k] < 0 ? -r[k] : r[k]; if (a > m) m = a; }
    float sc = m > 0 ? m / 127.f : 1.f; s[n] = sc; int8_t *qr = q + (size_t)n * K;
    for (int k = 0; k < K; ++k) { float v = r[k] / sc; int iv = (int)(v < 0 ? v - 0.5f : v + 0.5f); qr[k] = (int8_t)(iv > 127 ? 127 : iv < -127 ? -127 : iv); }
  }
}

// ---- rotated LFM2-MoE expert program (gate/up/down int4 per-channel in the rotated basis, in-graph blockdiag(H256)/16)
// Layout from kernels/*.g6map (tools/export_rot_map.py): nibble position(n, k) = P00 + B[n] + S[k]; nibble = q + 8;
// row scale = f32 max(s, FLT_MIN) at word scale_word[n]; fixed template bytes; d1 = input rotation signs.
#include <stdio.h>
#include <stdlib.h>
enum { MAP_DIM = 1 << 20 };                                     // no layer has more rows or columns
static int map_run(uint32_t p1, uint32_t off, uint32_t len) { return off <= p1 && len <= p1 - off; }   // a piece of a map lies inside the weights
static int map_scale(uint32_t p1, int32_t w) { return w >= 0 && 4 * (int64_t)w + 4 <= (int64_t)p1; }                  // and so does a row's scale (word w)
struct g6_rotmap { uint32_t p1; struct { uint32_t N, K; int64_t p00; int32_t *B, *S, *W; } m[2]; uint32_t nruns; uint32_t *roff, *rlen; uint8_t **rdat; int8_t d1[2048]; };
static void rotmap_free(g6_rotmap *r) { if (!r) return; for (int i = 0; i < 2; ++i) { free(r->m[i].B); free(r->m[i].S); free(r->m[i].W); } for (uint32_t i = 0; r->rdat && i < r->nruns; ++i) free(r->rdat[i]); free(r->roff); free(r->rlen); free(r->rdat); free(r); }
g6_rotmap *g6_rotmap_load(const char *path) {
  FILE *f = fopen(path, "rb"); if (!f) { perror(path); return NULL; } char mg[8]; uint32_t v[2]; g6_rotmap *r = calloc(1, sizeof *r); if (!r) { fclose(f); return NULL; }
  if (fread(mg, 1, 8, f) != 8 || memcmp(mg, "G6MAPROT", 8) || fread(v, 4, 2, f) != 2) goto bad; r->p1 = v[1];
  for (int i = 0; i < 2; ++i) {
    if (fread(&r->m[i].N, 4, 1, f) != 1 || fread(&r->m[i].K, 4, 1, f) != 1 || fread(&r->m[i].p00, 8, 1, f) != 1) goto bad;
    uint32_t N = r->m[i].N, K = r->m[i].K; if (!N || !K || N > MAP_DIM || K > MAP_DIM) goto bad;
    r->m[i].B = malloc(4 * (size_t)N); r->m[i].S = malloc(4 * (size_t)K); r->m[i].W = malloc(4 * (size_t)N); if (!r->m[i].B || !r->m[i].S || !r->m[i].W) goto bad;
    if (fread(r->m[i].B, 4, N, f) != N || fread(r->m[i].S, 4, K, f) != K || fread(r->m[i].W, 4, N, f) != N) goto bad;
  }
  if (fread(&r->nruns, 4, 1, f) != 1 || r->nruns > r->p1) goto bad; r->roff = calloc(r->nruns + 1u, 4); r->rlen = calloc(r->nruns + 1u, 4); r->rdat = calloc(r->nruns + 1u, sizeof(uint8_t *));
  if (!r->roff || !r->rlen || !r->rdat) goto bad;
  for (uint32_t i = 0; i < r->nruns; ++i) { if (fread(&r->roff[i], 4, 1, f) != 1 || fread(&r->rlen[i], 4, 1, f) != 1 || !map_run(r->p1, r->roff[i], r->rlen[i])) goto bad;
    r->rdat[i] = malloc(r->rlen[i] + 1u); if (!r->rdat[i] || fread(r->rdat[i], 1, r->rlen[i], f) != r->rlen[i]) goto bad; }
  for (int i = 0; i < 2; ++i) {                                    // every weight (half bytes) and every scale lands inside the weights
    int64_t lo = r->m[i].S[0], hi = lo; for (uint32_t k = 1; k < r->m[i].K; ++k) { const int64_t v = r->m[i].S[k]; if (v < lo) lo = v; if (v > hi) hi = v; }
    for (uint32_t n = 0; n < r->m[i].N; ++n) { int64_t b; if (__builtin_add_overflow(r->m[i].p00, (int64_t)r->m[i].B[n], &b) || b > INT64_MAX / 2 || b + lo < 0 || (b + hi) >> 1 >= (int64_t)r->p1 || !map_scale(r->p1, r->m[i].W[n])) goto bad; }
  }
  char tag[2]; uint32_t nd; if (fread(tag, 1, 2, f) != 2 || memcmp(tag, "D1", 2) || fread(&nd, 4, 1, f) != 1 || nd != 2048 || fread(r->d1, 1, 2048, f) != 2048) goto bad;
  fclose(f); return r;
bad:
  fprintf(stderr, "[npu_g6] bad rot map %s\n", path); fclose(f); rotmap_free(r); return NULL;
}
size_t g6_rotmap_p1_size(const g6_rotmap *r) { return r->p1; }
const int8_t *g6_rotmap_d1(const g6_rotmap *r) { return r->d1; }
static float h2f(uint16_t h) {
  uint32_t s = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 31, m = h & 1023, u;
  if (!e) { if (!m) u = s; else { e = 127 - 15 + 1; while (!(m & 1024)) { m <<= 1; --e; } m &= 1023; u = s | (e << 23) | (m << 13); } }
  else if (e == 31) u = s | 0x7f800000 | (m << 13); else u = s | ((e + 127 - 15) << 23) | (m << 13);
  float f; memcpy(&f, &u, 4); return f;
}
// Q4_0 block = fp16 d + 16 bytes (low nibbles: elements 0..15, high: 16..31), value = (nibble - 8) * d.
// rows: matrix row count, cols: elements per row. Writes each row's nibbles at (P00 + B[row0 + n] + S[k]); returns -1
// if a row's block scales differ (not per-channel).
static int put_q40(uint8_t *o, const g6_rotmap *r, int mi, int row0, const uint8_t *src, int rows, int cols) {
  const int nb = cols / 32; const float FLT_MIN_ = 1.17549435e-38f;
  for (int n = 0; n < rows; ++n) {
    const uint8_t *row = src + (size_t)n * nb * 18; uint16_t d0; memcpy(&d0, row, 2);
    const int64_t base = r->m[mi].p00 + r->m[mi].B[row0 + n];
    for (int b = 0; b < nb; ++b) {
      const uint8_t *blk = row + (size_t)b * 18; uint16_t d; memcpy(&d, blk, 2); if (d != d0) return -1;
      for (int j = 0; j < 32; ++j) {
        const uint8_t nib = j < 16 ? (blk[2 + j] & 15) : (blk[2 + j - 16] >> 4);
        const int64_t p = base + r->m[mi].S[b * 32 + j]; uint8_t *byte = o + (p >> 1);
        if (p & 1) *byte = (uint8_t)((*byte & 0x0f) | (nib << 4)); else *byte = (uint8_t)((*byte & 0xf0) | nib);
      }
    }
    float sc = h2f(d0); if (sc < FLT_MIN_) sc = FLT_MIN_; memcpy(o + 4 * (size_t)r->m[mi].W[row0 + n], &sc, 4);
  }
  return 0;
}
int g6_pack_rot_expert_q40(void *dst, const g6_rotmap *r, const void *gate, const void *up, const void *down) {
  uint8_t *o = (uint8_t *)dst; memset(o, 0, r->p1);
  for (uint32_t i = 0; i < r->nruns; ++i) memcpy(o + r->roff[i], r->rdat[i], r->rlen[i]);
  const int nff = (int)r->m[0].N / 2, K13 = (int)r->m[0].K, N2 = (int)r->m[1].N, K2 = (int)r->m[1].K;
  if (put_q40(o, r, 0, 0, gate, nff, K13) || put_q40(o, r, 0, nff, up, nff, K13) || put_q40(o, r, 1, 0, down, N2, K2)) return -1;
  return 0;
}

// ---- int4 FC tile (tools/p1_decode_i4.py): nibble position(n, k) = P00 + B[n] + S[k] (low nibble first), nibble = q + 8;
// row scale = f32 max(s, FLT_MIN) at word scale_word[n]; constant template runs copied first.
struct g6_i4map { uint32_t p1, N, K; int64_t P00; int32_t *B, *S, *sw; uint32_t nruns; uint32_t *ro, *rl; uint8_t **rb;
                  int64_t *Bb; int32_t *Sb; };   // byte mode (set at load when k = 2j, 2j+1 share a byte and every position fits): byte = Bb[n] + Sb[j]
static void i4map_bytemode(g6_i4map *m) {
  if ((m->K & 1) || (m->P00 & 1)) return;
  int64_t bmin = INT64_MAX, bmax = INT64_MIN, smin = INT64_MAX, smax = INT64_MIN;
  for (uint32_t n = 0; n < m->N; ++n) { if (m->B[n] & 1) return; if (m->B[n] < bmin) bmin = m->B[n]; if (m->B[n] > bmax) bmax = m->B[n]; }
  for (uint32_t k = 0; k < m->K; k += 2) { if ((m->S[k] & 1) || m->S[k + 1] != m->S[k] + 1) return; if (m->S[k] < smin) smin = m->S[k]; if (m->S[k] > smax) smax = m->S[k]; }
  if (m->P00 + bmin + smin < 0 || ((m->P00 + bmax + smax) >> 1) >= (int64_t)m->p1) return;
  for (uint32_t n = 0; n < m->N; ++n) if (m->sw[n] < 0 || 4 * (int64_t)m->sw[n] + 4 > (int64_t)m->p1) return;
  m->Bb = malloc(8 * (size_t)m->N); m->Sb = malloc(4 * (size_t)(m->K / 2));
  for (uint32_t n = 0; n < m->N; ++n) m->Bb[n] = (m->P00 + m->B[n]) >> 1;
  for (uint32_t j = 0; j < m->K / 2; ++j) m->Sb[j] = m->S[2 * j] >> 1;
}
static void i4map_free(g6_i4map *m) { for (uint32_t i = 0; m->rb && i < m->nruns; ++i) free(m->rb[i]); free(m->B); free(m->S); free(m->sw); free(m->ro); free(m->rl); free(m->rb); free(m->Bb); free(m->Sb); free(m); }
g6_i4map *g6_i4map_load(const char *path) {
  FILE *f = fopen(path, "rb"); if (!f) return NULL; char mg[8]; g6_i4map *m = calloc(1, sizeof *m); int ok = 1; if (!m) { fclose(f); return NULL; }
  ok &= fread(mg, 1, 8, f) == 8 && !memcmp(mg, "G6I4MAP1", 8);
  ok &= ok && fread(&m->p1, 4, 1, f) == 1 && fread(&m->N, 4, 1, f) == 1 && fread(&m->K, 4, 1, f) == 1 && fread(&m->P00, 8, 1, f) == 1;
  ok = ok && m->N && m->K && m->N <= MAP_DIM && m->K <= MAP_DIM;
  if (ok) { m->B = malloc(4 * (size_t)m->N); m->S = malloc(4 * (size_t)m->K); m->sw = malloc(4 * (size_t)m->N);
    ok = m->B && m->S && m->sw && fread(m->B, 4, m->N, f) == m->N && fread(m->S, 4, m->K, f) == m->K && fread(m->sw, 4, m->N, f) == m->N && fread(&m->nruns, 4, 1, f) == 1 && m->nruns <= m->p1; }
  if (ok) { m->ro = calloc(m->nruns + 1u, 4); m->rl = calloc(m->nruns + 1u, 4); m->rb = calloc(m->nruns + 1u, sizeof(void *)); ok = m->ro && m->rl && m->rb;
    for (uint32_t i = 0; ok && i < m->nruns; ++i) { ok &= fread(&m->ro[i], 4, 1, f) == 1 && fread(&m->rl[i], 4, 1, f) == 1 && map_run(m->p1, m->ro[i], m->rl[i]);
      if (ok) { m->rb[i] = malloc(m->rl[i] + 1u); ok = m->rb[i] && fread(m->rb[i], 1, m->rl[i], f) == m->rl[i]; } } }
  for (uint32_t i = 0; ok && i < m->N; ++i) ok = map_scale(m->p1, m->sw[i]);
  fclose(f); if (!ok) { i4map_free(m); return NULL; } i4map_bytemode(m); return m;
}
size_t g6_i4map_p1_size(const g6_i4map *m) { return m->p1; }
int g6_i4map_N(const g6_i4map *m) { return (int)m->N; }
int g6_i4map_K(const g6_i4map *m) { return (int)m->K; }
int g6_pack_i4(void *dst_, const g6_i4map *m, const int8_t *q, const float *s) {
  uint8_t *dst = (uint8_t *)dst_; memset(dst, 0, m->p1);
  for (uint32_t i = 0; i < m->nruns; ++i) memcpy(dst + m->ro[i], m->rb[i], m->rl[i]);
  if (m->Bb) {                                             // byte mode: positions checked at load, one store per pair
    const uint32_t J = m->K / 2;
    for (uint32_t n = 0; n < m->N; ++n) {
      uint8_t *o = dst + m->Bb[n]; const int8_t *qr = q + (size_t)n * m->K;
      for (uint32_t j = 0; j < J; ++j) o[m->Sb[j]] |= (uint8_t)((uint8_t)(qr[2 * j] + 8) | (uint8_t)(qr[2 * j + 1] + 8) << 4);
      const float sc = s[n] > 0 ? s[n] : 1.17549435e-38f; memcpy(dst + 4 * (size_t)m->sw[n], &sc, 4);
    }
    return 0;
  }
  for (uint32_t n = 0; n < m->N; ++n) {
    const int64_t bn = m->P00 + m->B[n]; const int8_t *qr = q + (size_t)n * m->K;
    for (uint32_t k = 0; k < m->K; ++k) {
      const int64_t pos = bn + m->S[k]; const uint8_t v = (uint8_t)(qr[k] + 8);
      if (pos < 0 || (pos >> 1) >= (int64_t)m->p1) return -1;
      if (pos & 1) dst[pos >> 1] |= (uint8_t)(v << 4); else dst[pos >> 1] |= v;
    }
    const float sc = s[n] > 0 ? s[n] : 1.17549435e-38f; memcpy(dst + 4 * (size_t)m->sw[n], &sc, 4);
  }
  return 0;
}
