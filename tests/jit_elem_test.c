// TEST ONLY: simple steps on the matrix part against double math
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "npu_g6.h"
const char *g6_last_error(void) __attribute__((weak));
#define g6_last_error() (g6_last_error ? g6_last_error() : "see the messages above")   // not in every version of the library
int main(int c, char **v) { (void)c; char p[800]; g6_dev *d = g6_open(6); int bad = 0; g6_buf *p1 = g6_alloc(d, 131072); for (int i = 0; i < 32768; ++i) ((float *)p1->host)[i] = 1.f; g6_flush(p1);
  const char *K[] = { "mul", "silu", "swiglu" }; const int nc[] = { 7, 9, 9 }; enum { N = 4 }; const size_t sz = N * 131072; for (int k = 0; k < 3; ++k) { snprintf(p, sizeof p, "%s/%s", v[1], K[k]); g6_prog *g = g6_load(d, p); void *b = g ? g6_bind_buf(d, g, p1) : NULL; if (!b) { printf("%s: load %s\n", K[k], g6_last_error()); return 2; }
    g6_buf *x = g6_alloc(d, 4096 + 2 * sz), *y = g6_alloc(d, sz + 4096); int *q = x->host; float *A = (float *)((char *)x->host + 4096), *B = (float *)((char *)A + sz); srand(3); for (int i = 0; i < N * 32768; ++i) { A[i] = (rand() / (float)RAND_MAX - .5f) * 16; B[i] = (rand() / (float)RAND_MAX - .5f) * 6; } q[0] = N; q[1] = 2; q[2] = nc[k]; q[3] = 4096; q[4] = 4096 + (int)sz; q[5] = (int)sz; memset(y->host, 0x7f, y->size); g6_flush(x); g6_flush(y);
    double best = 1e18; for (int r = 0; r < 20; ++r) { void *h = g6_submit(d, b, &x, 1, &y, 1); if (!h || g6_wait(h)) { printf("%s: call failed %s\n", K[k], g6_last_error()); bad = 1; goto next; } g6_invalidate(y); const double cy = (double)*(unsigned long long *)((char *)y->host + sz); if (cy < best) best = cy; }
    { double e = 0, s = 0, t = 0; int first = -1; const float *Y = y->host; for (int i = 0; i < N * 32768; ++i) { const double si = A[i] / (1 + exp(-(double)A[i])), w = k == 0 ? (double)A[i] * B[i] : k == 1 ? si : si * B[i], f = fabs(Y[i] - w); if (!(f <= e)) e = f; s += f * f; t += w * w; if (first < 0 && !(f < 0.05)) first = i; } const double rel = sqrt(s / t); const int ok = rel < 1e-3; bad |= !ok; printf("%-6s %s relative error %.1e, largest %.1e, %.2f cycles per value", K[k], ok ? "ok " : "BAD", rel, e, best / (N * 32768)); if (first >= 0) printf(" | first off at %d: a %.3f b %.3f NPU %.4f", first, A[first], B[first], Y[first]); puts(""); }
    next: g6_unbind(d, b); g6_unload(d, g); g6_buf_free(x); g6_buf_free(y); } puts(bad ? "FAILED" : "PASS"); return bad; }
