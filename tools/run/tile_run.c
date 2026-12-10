// tile_run.c — TEST: N x K int8 FC as a looped grid of 1024x1024 tiles (one NPU call) vs the whole-matrix template.
//   tile_run tile <tile_dir> N K R [iters]      (tile_dir: p0 patched with tile_cave.s)
//   tile_run whole <template_dir> N K R [iters] (stock fc<N>x<K>_r<R> template)
// Random int8 weights / per-row scales / int8 x; reference y[r][n] = sum_k x[r][k]/127 * q[n][k] * s[n] (double).
// build: clang -O2 -I$RT/core/include -o tile_run tile_run.c $RT/core/src/npu_g6.c $RT/core/src/npu_g6_pack.c -ldl -lm
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "npu_g6.h"
#define TN 1024
#define TK 1024
static size_t al(size_t n, size_t a) { return (n + a - 1) / a * a; }
int main(int argc, char **argv) {
  if (argc < 6) { fprintf(stderr, "usage: %s tile|whole <dir> N K R [iters]\n", argv[0]); return 1; }
  const int tile = !strcmp(argv[1], "tile"); const char *dir = argv[2];
  const int N = atoi(argv[3]), K = atoi(argv[4]), R = atoi(argv[5]), iters = argc > 6 ? atoi(argv[6]) : 50;
  int8_t *q = malloc((size_t)N * K), *x = malloc((size_t)R * K); float *s = malloc(N * 4);
  srand(12345); for (size_t i = 0; i < (size_t)N * K; ++i) q[i] = (int8_t)(rand() % 255 - 127);
  for (int n = 0; n < N; ++n) s[n] = 1e-4f * (1 + (rand() % 1000) / 1000.f);
  for (size_t i = 0; i < (size_t)R * K; ++i) x[i] = (int8_t)(rand() % 255 - 127);
  g6_dev *d = g6_open(6); if (!d) return 2; g6_prog *p = g6_load(d, dir); if (!p) return 3;
  const int Q = N / TN, P = K / TK; const size_t tws = g6_pack_i8_size(TN, TK, 64);
  const int CW = K == 7168 ? 112 : 64;   // whole-matrix template column chunk
  g6_buf *w = g6_alloc(d, tile ? tws * Q * P : g6_pack_i8_size(N, K, CW)); if (!w) return 4;
  if (tile) {
    int8_t *tq = malloc((size_t)TN * TK);
    for (int qi = 0; qi < Q; ++qi) for (int pi = 0; pi < P; ++pi) {
      for (int n = 0; n < TN; ++n) memcpy(tq + (size_t)n * TK, q + (size_t)(qi * TN + n) * K + pi * TK, TK);
      g6_pack_i8((char *)w->host + (size_t)(qi * P + pi) * tws, tq, s + qi * TN, TN, TK, 64, 1.0f / 127);
    }
    free(tq);
  } else g6_pack_i8(w->host, q, s, N, K, CW, 1.0f / 127);
  g6_flush(w);
  void *g = g6_bind_buf(d, p, w); if (!g) return 5;
  const size_t in_sz = g6_in_size(g, 0), out_sz = g6_out_size(g, 0);
  const size_t xs = al((size_t)R * TK, 4096), os = al(out_sz, 4096);
  g6_buf *in = g6_alloc(d, tile ? 0x1000 + xs * P : al(in_sz, 64)), *out = g6_alloc(d, tile ? os * Q * P : al(out_sz, 64));
  if (!in || !out) return 6;
  if (tile) {
    uint32_t *cb = (uint32_t *)in->host; cb[0] = Q; cb[1] = P; cb[2] = (uint32_t)tws; cb[3] = (uint32_t)xs; cb[4] = (uint32_t)os;
    for (int pi = 0; pi < P; ++pi) for (int r = 0; r < R; ++r) memcpy((char *)in->host + 0x1000 + pi * xs + (size_t)r * TK, x + (size_t)r * K + pi * TK, TK);
  } else memcpy(in->host, x, (size_t)R * K);
  g6_flush(in);
  fprintf(stderr, "%s %s: N %d K %d R %d | in %zu out %zu (program) | tiles %d x %d, tile p1 %zu B\n", argv[1], dir, N, K, R, in_sz, out_sz, Q, P, tws);
  double best = 1e30, sum = 0;
  for (int it = -3; it < iters; ++it) {
    double a = g6_now_ms(); void *rq = g6_submit(d, g, &in, 1, &out, 1); if (!rq || g6_wait(rq)) { fprintf(stderr, "[FAIL] submit/wait\n"); return 7; }
    double t = g6_now_ms() - a; if (it >= 0) { sum += t; if (t < best) best = t; }
  }
  g6_invalidate(out);
  double worst = 1, err = 0, ref_max = 0;
  for (int r = 0; r < R; ++r) {
    double ab = 0, aa = 0, bb = 0;
    for (int n = 0; n < N; ++n) {
      double ref = 0; for (int k = 0; k < K; ++k) ref += (double)x[(size_t)r * K + k] * q[(size_t)n * K + k]; ref *= s[n] / 127.0;
      double got = 0;
      if (tile) { const int qi = n / TN, j = n % TN; for (int pi = 0; pi < P; ++pi) got += ((float *)((char *)out->host + (size_t)(qi * P + pi) * os))[(size_t)r * TN + j]; }
      else got = ((float *)out->host)[(size_t)r * N + n];
      ab += ref * got; aa += ref * ref; bb += got * got; err = fmax(err, fabs(ref - got)); ref_max = fmax(ref_max, fabs(ref));
    }
    worst = fmin(worst, ab / (sqrt(aa * bb) + 1e-30));
  }
  printf("RESULT %s N %d K %d R %d: best %.3f ms mean %.3f ms | worst-row cos %.7f max|err| %.3g (ref max %.3g)\n", argv[1], N, K, R, best, sum / iters, worst, err, ref_max);
  return 0;
}
