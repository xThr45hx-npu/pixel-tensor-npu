// TEST ONLY: graph_test SHELL_DIR P0_FILE MODEL_DIR: a PyTorch layer in one NPU call, compared with PyTorch step by step (w.bin has every result). Names the first step that is off.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "npu_g6.h"
#include "../backends/pytorch/g6_graph.h"
#include "../kernels/graph/graph.h"
static float *key; static long nk;
static int check(const char *name, const char *kind, const float *y, long n, long at, int show, double *rel) { double e = 0, m = 0, s = 0, t = 0; for (long i = 0; i < n; ++i) { const double w = key[at + i], d = fabs(y[i] - w); if (!(d <= e)) e = d; m = fmax(m, fabs(w)); s += d * d; t += w * w; } *rel = t > 0 ? sqrt(s / t) : sqrt(s); const int bad = !(*rel < 2e-3); if (show || bad) printf("  %-12s %-20s %7ld values  largest error %.1e of %.3g, relative %.1e%s\n", name, kind, n, e, m, *rel, bad ? "  <-- OFF" : ""); return bad; }
int main(int c, char **v) {
  if (c < 4) return 2; char p[1024]; snprintf(p, sizeof p, "%s/w.bin", v[3]); FILE *f = fopen(p, "rb"); if (!f) return 2; fseek(f, 0, SEEK_END); nk = ftell(f) / 4; rewind(f); key = malloc((size_t)nk * 4); if (fread(key, 4, (size_t)nk, f) != (size_t)nk) return 2; fclose(f);
  g6_dev *d = g6_open(6); if (!d) return 2; int bad = 0; float *b = malloc((size_t)nk * 4); double rel, worst = 0; const char *wn = "", *nm, *kd;
  static const int KEEP[] = { 1, 2, 0 }; for (int kk = 0; kk < 3; ++kk) { const int keep = KEEP[kk]; const double t0 = g6_now_ms(); g6_graph *g = g6_graph_open(d, v[1], v[2], v[3], keep); const double t1 = g6_now_ms(); if (!g) { printf("%s\n", g6_graph_error()); return 1; } printf("model files -> ready to run: %.0f ms, nothing compiled, packed weights %s\n", t1 - t0, g6_graph_from_file(g) ? "from the file" : "made now"); int st, ns, ti, co; size_t ob; g6_graph_info(g, &st, &ns, &ti, &co, &ob);
    if (g6_graph_run(g)) { printf("%s\n", g6_graph_error()); return 1; }
    if (keep) { worst = 0; int n = 0; for (int i = 0;; ++i) { const long k = g6_graph_value(g, i, &nm, &kd, b, nk); if (k < 0) break; if (!k) continue; ++n; const int o = check(nm, kd, b, k, g6_graph_key(g, i), 0, &rel); if (rel > worst) worst = rel, wn = strdup(nm); if (o) { printf("first step that is off: %s (%s)\n", nm, kd); bad = 1; break; } } printf(keep == 1 ? "every step on its own: %d of %d" : "groups of steps: %d of %d",n,st); printf(" results compared with PyTorch, %s; largest relative error %.1e (%s)\n", bad ? "ONE IS OFF" : "all right", worst, wn); }
    else {  size_t n; const float *y = g6_graph_output(g, &n); long at = -1; for (int i = 0; g6_graph_value(g, i, &nm, &kd, b, 0) >= 0; ++i) if (g6_graph_key(g, i) >= 0) at = g6_graph_key(g, i); float *first = malloc(n * 4); memcpy(first, y, n * 4); bad |= check("output", "one NPU call", y, (long)n, at, 1, &rel); double best = 1e9; int same = 1; for (int k = 0; k < 200; ++k) { const double t = g6_now_ms(); if (g6_graph_run(g)) { printf("%s\n", g6_graph_error()); return 1; } const double q = g6_now_ms() - t; if (q < best) best = q; same &= !memcmp(first, g6_graph_output(g, &n), n * 4); }
      printf("%d PyTorch steps -> 1 NPU call with %d steps (%d matrices, %d real copies), %.2f MB for intermediate results; 200 runs %s, fastest call %.2f ms\n", st, ns, ti, co, (double)ob / 1e6, same ? "with the same bytes" : "NOT the same", best); bad |= !same;
      static const char *N[] = { "blocks (without waiting)", "flush", "copy", "add", "sub", "mul", "div", "1/sqrt", "sigmoid", "mean", "softmax", "attention products", "softmax over heads", "positions" }; int all = 0; for (int o = 0; o < 14; ++o) { int cn, bk; const double cy = g6_graph_cycles(g, o, &cn, &bk); all += bk; if (cn) printf("  %-26s %3d x  %8.0f cycles%s\n", N[o], cn, cy, bk ? "  <-- TIMER WENT BACKWARDS" : ""); } if (all) { printf("%d steps with a broken timer\n", all); bad = 1; } }
    g6_graph_close(g); if (bad) break; }
  puts(bad ? "FAILED" : "PASS"); return bad; }
