// tile4_run.c — TEST: N x K matmul as a looped grid of 1024 x TK int4 FMA tiles (TK = the map's K: 1024, 2048 or 3072) (y = FC(x, w) + acc, accumulated on the NPU).
//   tile4_run <prog_dir> <map.g6i4> N K M [iters]
// Weights: random f32 -> per (row, TK-slice): Hadamard-rotated (signs d1) + int4 per-row scale (max/7) -> packed via the map.
// x: random f32 [M, K] -> rotated per slice. Reference 1: same int4 weights (program/loop exactness). Reference 2: f32 weights.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <float.h>
#include "npu_g6.h"
#define TN 1024
static int TK = 2048;                                     // tile width = the map's K (1024, 2048, 3072; not a power of 2: 1024-point blocks)
typedef struct { uint32_t p1, N, K; int64_t P00; int32_t *B, *S, *sw; uint32_t nruns; uint32_t *ro, *rl; uint8_t **rb; } i4map;
static i4map *mload(const char *p) {
  FILE *f = fopen(p, "rb"); if (!f) return NULL; char mg[8]; i4map *m = calloc(1, sizeof *m);
  if (fread(mg, 1, 8, f) != 8 || memcmp(mg, "G6I4MAP1", 8)) return NULL;
  fread(&m->p1, 4, 1, f); fread(&m->N, 4, 1, f); fread(&m->K, 4, 1, f); fread(&m->P00, 8, 1, f);
  m->B = malloc(4 * m->N); m->S = malloc(4 * m->K); m->sw = malloc(4 * m->N);
  fread(m->B, 4, m->N, f); fread(m->S, 4, m->K, f); fread(m->sw, 4, m->N, f); fread(&m->nruns, 4, 1, f);
  m->ro = malloc(4 * m->nruns); m->rl = malloc(4 * m->nruns); m->rb = malloc(sizeof(void *) * m->nruns);
  for (uint32_t i = 0; i < m->nruns; ++i) { fread(&m->ro[i], 4, 1, f); fread(&m->rl[i], 4, 1, f); m->rb[i] = malloc(m->rl[i]); fread(m->rb[i], 1, m->rl[i], f); }
  fclose(f); return m;
}
static void pack4(const i4map *m, uint8_t *dst, const int8_t *q, const float *s) {   // q [N][K] in [-8,7], s [N]
  memset(dst, 0, m->p1); for (uint32_t i = 0; i < m->nruns; ++i) memcpy(dst + m->ro[i], m->rb[i], m->rl[i]);
  for (uint32_t n = 0; n < m->N; ++n) {
    const int64_t bn = m->P00 + m->B[n]; const int8_t *qr = q + (size_t)n * m->K;
    for (uint32_t k = 0; k < m->K; ++k) { const int64_t pos = bn + m->S[k]; const uint8_t v = (uint8_t)(qr[k] + 8);
      if (pos & 1) dst[pos >> 1] |= v << 4; else dst[pos >> 1] |= v; }
    float sc = s[n] > 0 ? s[n] : FLT_MIN; memcpy(dst + 4 * (size_t)m->sw[n], &sc, 4);
  }
}
static void fwht(float *x, int n) { for (int h = 1; h < n; h <<= 1) for (int i = 0; i < n; i += 2 * h) for (int j = i; j < i + h; ++j) { float a = x[j], b = x[j + h]; x[j] = a + b; x[j + h] = a - b; } }
static size_t al(size_t n) { return (n + 4095) & ~(size_t)4095; }
int main(int argc, char **argv) {
  if (argc < 6) { fprintf(stderr, "usage: %s prog map N K M [iters]\n", argv[0]); return 1; }
  const char *dir = argv[1]; i4map *mp = mload(argv[2]); if (!mp) { fprintf(stderr, "map\n"); return 1; } TK = (int)mp->K;
  const int N = atoi(argv[3]), K = atoi(argv[4]), M = atoi(argv[5]), iters = argc > 6 ? atoi(argv[6]) : 50, Q = N / TN, P = K / TK;
  float d1[4096]; srand(4321); for (int i = 0; i < TK; ++i) d1[i] = rand() & 1 ? 1.f : -1.f;
  const int HB = (TK & (TK - 1)) ? 1024 : TK; const float r = 1.f / sqrtf(HB);   // Hadamard block (whole slice if 2^n)
  float *W = malloc(sizeof(float) * N * K), *X = malloc(sizeof(float) * M * K);
  for (size_t i = 0; i < (size_t)N * K; ++i) W[i] = ((rand() % 2001) - 1000) * 1e-5f * (i % 97 == 0 ? 8 : 1);   // a few outliers
  for (size_t i = 0; i < (size_t)M * K; ++i) X[i] = ((rand() % 2001) - 1000) * 1e-3f;
  int8_t *Q4 = malloc((size_t)N * K); float *SC = malloc(sizeof(float) * N * P), row[4096];
  for (int n = 0; n < N; ++n) for (int p = 0; p < P; ++p) {
    for (int k = 0; k < TK; ++k) row[k] = W[(size_t)n * K + p * TK + k] * d1[k];
    for (int b = 0; b < TK; b += HB) fwht(row + b, HB); float mx = 0; for (int k = 0; k < TK; ++k) { row[k] *= r; mx = fmaxf(mx, fabsf(row[k])); }
    const float sc = mx / 7; SC[(size_t)n * P + p] = sc;
    for (int k = 0; k < TK; ++k) { int v = sc > 0 ? (int)lrintf(row[k] / sc) : 0; Q4[(size_t)n * K + p * TK + k] = (int8_t)(v < -8 ? -8 : v > 7 ? 7 : v); }
  }
  float *XR = malloc(sizeof(float) * M * K);                       // rotated x per slice
  for (int t = 0; t < M; ++t) for (int p = 0; p < P; ++p) { float *o = XR + (size_t)t * K + p * TK;
    for (int k = 0; k < TK; ++k) o[k] = X[(size_t)t * K + p * TK + k] * d1[k]; for (int b = 0; b < TK; b += HB) fwht(o + b, HB); for (int k = 0; k < TK; ++k) o[k] *= r; }
  g6_dev *d = g6_open(6); if (!d) return 2; g6_prog *pg = g6_load(d, dir); if (!pg) return 3;
  g6_buf *w = g6_alloc(d, (size_t)mp->p1 * Q * P); int8_t *tq = malloc((size_t)TN * TK); float ts[TN];
  for (int qi = 0; qi < Q; ++qi) for (int pi = 0; pi < P; ++pi) {
    for (int n = 0; n < TN; ++n) { memcpy(tq + (size_t)n * TK, Q4 + (size_t)(qi * TN + n) * K + pi * TK, TK); ts[n] = SC[(size_t)(qi * TN + n) * P + pi]; }
    pack4(mp, (uint8_t *)w->host + (size_t)(qi * P + pi) * mp->p1, tq, ts);
  }
  g6_flush(w); void *g = g6_bind_buf(d, pg, w); if (!g) return 5;
  const size_t xs = al((size_t)M * TK * 4), os = al((size_t)M * TN * 4), zoff = 0x1000 + xs * P;
  g6_buf *in0 = g6_alloc(d, zoff + os), *in1 = g6_alloc(d, al(g6_in_size(g, 1))), *out = g6_alloc(d, os * (Q + 2));
  uint32_t *cb = (uint32_t *)in0->host; cb[0] = Q; cb[1] = P; cb[2] = mp->p1; cb[3] = xs; cb[4] = os; cb[5] = zoff; cb[6] = os * Q;
  for (int p = 0; p < P; ++p) for (int t = 0; t < M; ++t) memcpy((char *)in0->host + 0x1000 + p * xs + (size_t)t * TK * 4, XR + (size_t)t * K + p * TK, TK * 4);
  memset((char *)in0->host + zoff, 0, os); g6_flush(in0); g6_flush(in1);
  fprintf(stderr, "N %d K %d M %d: tiles %d x %d, p1 %u B/tile; program in %zu/%zu out %zu\n", N, K, M, Q, P, mp->p1, g6_in_size(g, 0), g6_in_size(g, 1), g6_out_size(g, 0));
  g6_buf *ins[2] = { in0, in1 }; double best = 1e30, sum = 0;
  for (int it = -3; it < iters; ++it) { double a = g6_now_ms(); void *rq = g6_submit(d, g, ins, 2, &out, 1);
    if (!rq || g6_wait(rq)) { fprintf(stderr, "[FAIL] submit/wait\n"); return 7; } double t = g6_now_ms() - a; if (it >= 0) { sum += t; if (t < best) best = t; } }
  g6_invalidate(out);
  double w1 = 1, w2 = 1, e1 = 0;
  for (int t = 0; t < M; ++t) { double ab = 0, aa = 0, bb = 0, ab2 = 0, aa2 = 0;
    for (int n = 0; n < N; ++n) {
      double r4 = 0, rf = 0; for (int p = 0; p < P; ++p) { double sp = 0; for (int k = 0; k < TK; ++k) sp += (double)Q4[(size_t)n * K + p * TK + k] * XR[(size_t)t * K + p * TK + k]; r4 += sp * SC[(size_t)n * P + p]; }
      for (int k = 0; k < K; ++k) rf += (double)W[(size_t)n * K + k] * X[(size_t)t * K + k];
      const double got = ((float *)((char *)out->host + (size_t)(n / TN) * os))[(size_t)t * TN + n % TN];
      ab += r4 * got; aa += r4 * r4; bb += got * got; ab2 += rf * got; aa2 += rf * rf; e1 = fmax(e1, fabs(r4 - got));
    }
    w1 = fmin(w1, ab / sqrt(aa * bb + 1e-30)); w2 = fmin(w2, ab2 / sqrt(aa2 * bb + 1e-30)); }
  printf("RESULT int4-fma N %d K %d M %d: best %.3f ms mean %.3f ms | vs same-int4 ref worst cos %.7f max|err| %.3g | vs f32 weights worst cos %.5f\n", N, K, M, best, sum / iters, w1, e1, w2);
  return 0;
}
