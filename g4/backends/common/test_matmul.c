// test_matmul KERNELS_FOLDER : random matrices of several sizes (with a few much bigger values, as in real models) through g4_matmul against plain math
//   cc -O2 -I. -I../../include -o test_matmul test_matmul.c g4_matmul.c g4_program.c ../../src/npu_g4.c -ldl -lm
#include "g4_matmul.h"
#include "g4_program.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
static float rnd(void) { return sqrtf(-2 * logf(((float)rand() + 1.f) / ((float)RAND_MAX + 2.f))) * cosf(6.2831853f * ((float)rand() / (float)RAND_MAX)); }
int main(int c, char **v) { (void)c; int S[][3] = {{384, 384, 20}, {1536, 384, 20}, {384, 1536, 20}, {100, 60, 3}, {2048, 2048, 33}, {8192, 2048, 17}, {2048, 8192, 17}};
  for (int i = 0; i < 7; i++) for (int p = 1; p <= 2; p++) { int n = S[i][0], k = S[i][1], r = S[i][2]; float *w = malloc(4ul * n * k), *x = malloc(4ul * r * k), *y = malloc(4ul * r * n), *z = calloc((size_t)r * n, 4); srand(i);
    for (long j = 0; j < (long)n * k; j++) w[j] = rnd() * 0.05f * (j % 97 == 0 ? 6 : 1); for (int j = 0; j < r * k; j++) x[j] = rnd() * (j % k == 7 ? 20 : 1);
    double t0 = now(); g4mm *m = g4mm_new(v[1], w, n, k, p); double t1 = now(); if (!m) { printf("new: %s\n", g4p_error()); return 1; } g4mm_run(m, x, r, y); double t2 = now(); int e = 0; for (int q = 0; q < 20; q++) e |= g4mm_run(m, x, r, y); double t3 = now(); if (e) { printf("run: %s\n", g4p_error()); return 1; }
    for (int a = 0; a < r; a++) for (int j = 0; j < k; j++) { float xx = x[a * (long)k + j]; for (int b = 0; b < n; b++) z[a * (long)n + b] += w[b * (long)k + j] * xx; }
    double yy = 0, zz = 0, yz = 0, d = 0; for (long j = 0; j < (long)r * n; j++) { yy += (double)y[j] * y[j]; zz += (double)z[j] * z[j]; yz += (double)y[j] * z[j]; d += pow(y[j] - z[j], 2); }
    printf("%4d x %4d, %2d rows, %d pass%s: cosine %.6f, error %.3f %%, %d programs, ready in %5.0f ms, %6.2f ms per run\n", n, k, r, p, p > 1 ? "es" : "  ", yz / sqrt(yy * zz), 100 * sqrt(d / zz), g4mm_fits(v[1], n, k) * p, t1 - t0, (t3 - t2) / 20); (void)t2; g4mm_free(m); free(w); free(x); free(y); free(z);
  }
  fflush(stdout); return 0;
}
