// TEST ONLY: runs a language model made by lm_pack.py (one program or a row of them) word by word with our own library: the prompt's numbers, then always the most likely next word.
// usage: lm_run DIR NEW_WORDS ID ID ...     G6_TRANSPORT=tachyon: through Google's service.  LM_FROM=N: positions start at N.  LM_SAVE=FILE: the first logits.  LM_ONLY=i: load and call only program i (for G6_TACHYON_DUMP)
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include "npu_g6.h"
double g6_now_ms(void);
int main(int c, char **v) {
  char p[900]; long state = 0, words = 0; int np = 0; snprintf(p, sizeof p, "%s/lm.txt", v[1]); FILE *f = fopen(p, "r"); if (!f || fscanf(f, "programs %d state_bytes %ld words %ld", &np, &state, &words) != 3 || np < 1 || np > 16) { puts("lm.txt?"); return 2; } fclose(f);
  const int only = getenv("LM_ONLY") ? atoi(getenv("LM_ONLY")) : -1, from = getenv("LM_FROM") ? atoi(getenv("LM_FROM")) : 0; g6_dev *d = g6_open(6); if (!d) return 2; void *b[16] = {0}; g6_buf *out[16] = {0};
  for (int i = 0; i < np; ++i) { if (only >= 0 && i != only) continue; snprintf(p, sizeof p, "%s/p%d", v[1], i); g6_prog *pr = g6_load(d, p); if (!pr) { puts("load failed"); return 2; }
    snprintf(p, sizeof p, "%s/p%d/p1.bin", v[1], i); f = fopen(p, "rb"); if (!f) { puts("weights?"); return 2; } fseek(f, 0, SEEK_END); const long wb = ftell(f); rewind(f); g6_buf *w = g6_alloc(d, (size_t)wb); if (!w || fread(w->host, 1, (size_t)wb, f) != (size_t)wb) { puts("weights do not load"); return 2; } fclose(f); g6_flush(w);
    b[i] = g6_bind_buf(d, pr, w); if (!b[i]) { puts("bind failed"); return 2; } if (getenv("LM_TWICE")) { g6_prog *p2 = g6_load(d, p[0] ? (snprintf(p, sizeof p, "%s/p%d", v[1], i), p) : p); if (!p2 || !g6_bind_buf(d, p2, w)) { puts("second bind failed"); return 2; } }   /* LM_TWICE: the same program a second time on the same weights, to get a file with two entry points (f0, f1) */ out[i] = g6_alloc(d, (size_t)(i == np - 1 ? (words * 4 + 4095) / 4096 * 4096 : 4096)); }
  g6_buf *word = g6_alloc(d, 4096), *st = g6_alloc(d, (size_t)state), *pos = g6_alloc(d, 4096); memset(word->host, 0, 4096); memset(st->host, 0, (size_t)state); g6_flush(st);
  const int more = atoi(v[2]), n = c - 3; int id = 0; double sum = 0; printf("transport %d, %d program(s), state %ld MB, %d prompt words\n", g6_transport(d), np, state >> 20, n);
  if (only >= 0) { *(float *)pos->host = 1e9f; g6_flush(pos); g6_flush(word); g6_buf *in[3] = { word, st, pos }; void *q = g6_submit(d, b[only], in, 3, &out[only], 1); printf("program %d alone, position past the end: %s\n", only, q && !g6_wait(q) ? "ran" : "FAILED"); return 0; }
  for (int k = 0; k < n + more - 1; ++k) { if (k < n) id = atoi(v[3 + k]); *(float *)word->host = (float)id; *(float *)pos->host = (float)(k + from); g6_flush(word); g6_flush(pos); const double t0 = g6_now_ms();
    for (int i = 0; i < np; ++i) { g6_buf *in[3] = { i ? out[i - 1] : word, st, pos }; void *q = g6_submit(d, b[i], in, 3, &out[i], 1); if (!q || g6_wait(q)) { printf("\ncall %d, program %d failed\n", k, i); return 1; } }
    g6_invalidate(out[np - 1]); const double t = g6_now_ms() - t0; if (k >= n) sum += t; if (!k && getenv("LM_SAVE")) { FILE *o = fopen(getenv("LM_SAVE"), "wb"); if (o) { fwrite(out[np - 1]->host, 4, (size_t)words, o); fclose(o); } }
    if (k >= n - 1) { const float *l = out[np - 1]->host; int best = 0; for (long i = 1; i < words; ++i) if (l[i] > l[best]) best = (int)i; id = best; printf("%d ", id); fflush(stdout); } }
  printf("\n%.1f ms per word\n", more > 1 ? sum / (more - 1) : 0); return 0; }
