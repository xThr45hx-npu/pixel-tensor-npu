// TEST ONLY: the steps of models with linear attention (Qwen3.5, Bonsai 2) on the NPU against double math in plain C: gated delta net with one and several words and kept states, fast Hadamard transform, words looked up in a table with 2 bits per value.
// delta_steps_test SHELL_DIR P0.bin; needs root
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../backends/pytorch/g6_graph.h"
#include "../kernels/graph/graph.h"
static float rnd(void) { static unsigned s = 11; s = s * 1664525u + 1013904223u; return (float)(s >> 8) / 8388608.f - 1.f; }
static double off(const float *a, const double *b, long n) { double d = 0, s = 1e-300; for (long i = 0; i < n; ++i) d += (a[i] - b[i]) * (a[i] - b[i]), s += b[i] * b[i]; return sqrt(d / s); }
enum { H = 32, HQ = 16, S = 128, ROWS = 600, D = 256 };
static int blocks(void *u, long at, int *bits) { (void)u; (void)at; *bits = 2; return 64; }
static int code(long r, long i) { return (int)((unsigned)(r * 7919 + i * 104729) * 2654435761u >> 30) - 2; }
static _Float16 scale_of(long r, long b) { return (_Float16)(.01f + .001f * (float)((r * 31 + b * 17) % 23)); }
static void block_row(void *u, long at, long row, int8_t *q, uint16_t *s) { (void)u; (void)at; for (long i = 0; i < D; ++i) q[i] = (int8_t)code(row, i); for (long b = 0; b < D / 64; ++b) { const _Float16 f = scale_of(row, b); memcpy(s + b, &f, 2); } }
static uint64_t hash(void *u, long at, long n) { (void)u; return (uint64_t)(at * 31 + n); }
static int fetch(void *u, long at, long n, float *to) { (void)u; (void)at; (void)n; (void)to; return 1; }
int main(int c, char **v) { if (c < 3) return 2; g6_dev *dev = g6_open(6); if (!dev) return 3; int bad = 0;
  const int T_[] = { 1, 5, 16 }, K_[] = { 1, 3, 3 };
  for (int q0 = 0; q0 < 3; ++q0) { const long T = T_[q0], K = K_[q0], out = T * H * S + K * H * S * S; char js[3000]; snprintf(js, sizeof js, "[[\"input\",\"q\",0,[1,%ld,%d,%d],-1],[\"input\",\"k\",1,[1,%ld,%d,%d],-1],[\"input\",\"v\",2,[1,%ld,%d,%d],-1],[\"input\",\"g\",3,[1,%ld,%d,1],-1],[\"input\",\"b\",4,[1,%ld,%d,1],-1],[\"input\",\"s\",5,[1,%d,%d,%d],-1],[\"input\",\"x\",6,[3,4096],-1],[\"input\",\"z\",7,[2,128],-1],[\"input\",\"i\",8,[5],-1],[\"param\",\"t\",[%d,%d],0],"
      "[\"op\",\"d\",\"delta.default\",[{\"n\":\"q\"},{\"n\":\"k\"},{\"n\":\"v\"},{\"n\":\"g\"},{\"n\":\"b\"},{\"n\":\"s\"},%ld],{},[1,1,%ld,%d]],[\"op\",\"h\",\"hadamard.default\",[{\"n\":\"x\"}],{},[3,4096]],[\"op\",\"h2\",\"hadamard.default\",[{\"n\":\"z\"}],{},[2,128]],[\"op\",\"w\",\"take.default\",[{\"n\":\"t\"},{\"n\":\"i\"}],{},[5,%d]],[\"out\",[{\"n\":\"d\"},{\"n\":\"h\"},{\"n\":\"h2\"},{\"n\":\"w\"}]]]",
      T, HQ, S, T, HQ, S, T, H, S, T, H, T, H, H, S, S, ROWS, D, K, T + K * S, H * S, D);
    const g6_graph_weights from = { .values = ROWS * D, .steps = js, .steps_length = strlen(js), .hash = hash, .fetch = fetch, .blocks = blocks, .block_row = block_row }; g6_graph *g = g6_graph_open_from(dev, v[1], v[2], "", 0, &from); if (!g) { printf("OFF  %s\n", g6_graph_error()); return 1; }
    size_t n; float *in[9]; for (int i = 0; i < 9; ++i) { in[i] = g6_graph_input(g, i, &n); const float f = i == 3 ? 0 : i == 2 ? 2.f : i == 5 ? .5f : i < 2 ? .15f : 1.f; for (size_t j = 0; j < n; ++j) in[i][j] = i == 3 ? -.02f * fabsf(rnd()) : i == 4 ? .5f + .5f * rnd() : rnd() * f; } const int want[5] = { 0, 599, 17, 300, 17 }; for (int i = 0; i < 5; ++i) in[8][i] = (float)want[i]; for (int i = 0; i < 64; ++i) in[6][4096 + i * 9] = 0; 
    if (g6_graph_run(g)) { printf("OFF  the NPU stopped: %s\n", g6_graph_error()); return 1; }
    double *y = calloc((size_t)out, 8), *st = malloc(sizeof(double) * H * S * S); for (long i = 0; i < H * S * S; ++i) st[i] = in[5][i];
    for (long t = 0; t < T; ++t) { for (long h = 0; h < H; ++h) { double *m = st + h * S * S, e = exp((double)in[3][t * H + h]), b = in[4][t * H + h]; const float *k = in[1] + (t * HQ + h % HQ) * S, *q = in[0] + (t * HQ + h % HQ) * S, *w = in[2] + (t * H + h) * S; for (long j = 0; j < S; ++j) { double p = 0; for (long i = 0; i < S; ++i) p += (m[j * S + i] *= e) * k[i]; const double dl = (w[j] - p) * b; double o = 0; for (long i = 0; i < S; ++i) o += (m[j * S + i] += dl * k[i]) * q[i]; y[(t * H + h) * S + j] = o / sqrt(S); } } const long back = T - 1 - t; if (back < K) memcpy(y + T * H * S + back * H * S * S, st, sizeof(double) * H * S * S); }
    double *hd = calloc(3 * 4096, 8), h2[256] = {0}, tk[5 * D]; for (int r = 0; r < 3; ++r) for (int i = 0; i < 4096; ++i) for (int j = 0; j < 4096; ++j) hd[r * 4096 + i] += (__builtin_popcount((unsigned)(i & j)) & 1 ? -1. : 1.) * in[6][r * 4096 + j] / 64; for (int r = 0; r < 2; ++r) for (int i = 0; i < 128; ++i) for (int j = 0; j < 128; ++j) h2[r * 128 + i] += (__builtin_popcount((unsigned)(i & j)) & 1 ? -1. : 1.) * in[7][r * 128 + j] / sqrt(128); for (int i = 0; i < 5; ++i) for (int j = 0; j < D; ++j) tk[i * D + j] = code(want[i], j) * (double)scale_of(want[i], j / 64);
    const float *r0 = g6_graph_result(g, 0, &n); const double d[] = { off(r0, y, T * H * S), off(r0 + T * H * S, y + T * H * S, (T < K ? T : K) * H * S * S), off(g6_graph_result(g, 1, &n), hd, 3 * 4096), off(g6_graph_result(g, 2, &n), h2, 256), off(g6_graph_result(g, 3, &n), tk, 5 * D) }; const char *nm[] = { "linear attention, results", "linear attention, states", "Hadamard 4096", "Hadamard 128", "words from a 2-bit table" };
    for (int i = 0; i < 5; ++i) { const int ok = d[i] < 2e-6; bad |= !ok; printf("%s %-26s %2ld words, %ld states kept: %.1e\n", ok ? "ok  " : "OFF ", nm[i], T, K, d[i]); } int ct, bk; const double cd = g6_graph_cycles(g, G_DELTA, &ct, &bk), ch = g6_graph_cycles(g, G_HADAMARD, &ct, &bk); printf("     cycles: linear attention %.0f per word, Hadamard %.0f for 3 x 4096 + 2 x 128\n", cd / (double)T, ch); g6_graph_close(g); free(y); free(st); free(hd); }
  puts(bad ? "FAILED" : "PASS"); return bad; }
