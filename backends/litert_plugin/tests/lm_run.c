// TEST ONLY: runs a language-model program (lm_pack.py) word by word with our own library: the prompt's numbers, then always the most likely next word.
// usage: lm_run DIR NEW_WORDS ID ID ...     G6_TRANSPORT=tachyon: through Google's service
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include "npu_g6.h"
double g6_now_ms(void);
int main(int c, char **v) {
  char p[900]; long state = 0, words = 0, wb = 0; snprintf(p, sizeof p, "%s/lm.txt", v[1]); FILE *f = fopen(p, "r"); if (!f || fscanf(f, "state_bytes %ld words %ld mask %*d weights_bytes %ld", &state, &words, &wb) != 3) { puts("lm.txt?"); return 2; } fclose(f);
  g6_dev *d = g6_open(6); if (!d) return 2; g6_prog *pr = g6_load(d, v[1]); if (!pr) { puts("load failed"); return 2; }
  g6_buf *w = g6_alloc(d, (size_t)wb); snprintf(p, sizeof p, "%s/p1.bin", v[1]); f = fopen(p, "rb"); if (!w || !f || fread(w->host, 1, (size_t)wb, f) != (size_t)wb) { puts("weights?"); return 2; } fclose(f); g6_flush(w);
  void *b = g6_bind_buf(d, pr, w); if (!b) { puts("bind failed"); return 2; }
  g6_buf *in[3] = { g6_alloc(d, 4096), g6_alloc(d, (size_t)state), g6_alloc(d, 4096) }, *out = g6_alloc(d, (size_t)((words * 4 + 4095) / 4096 * 4096)); memset(in[0]->host, 0, 4096); memset(in[1]->host, 0, (size_t)state); g6_flush(in[1]);
  const int more = atoi(v[2]), np = c - 3; int id = 0; double sum = 0; printf("transport %d, state %ld MB, %d prompt words\n", g6_transport(d), state >> 20, np);
  for (int k = 0; k < np + more - 1; ++k) { if (k < np) id = atoi(v[3 + k]); *(float *)in[0]->host = (float)id; *(float *)in[2]->host = (float)(k + (getenv("LM_FROM") ? atoi(getenv("LM_FROM")) : 0)); g6_flush(in[0]); g6_flush(in[2]); const double t0 = g6_now_ms();
    void *q = g6_submit(d, b, in, 3, &out, 1); if (!q || g6_wait(q)) { printf("\ncall %d failed\n", k); return 1; } g6_invalidate(out); const double t = g6_now_ms() - t0; if (k >= np) sum += t; if (!k && getenv("LM_SAVE")) { FILE *o = fopen(getenv("LM_SAVE"), "wb"); if (o) { fwrite(out->host, 4, (size_t)words, o); fclose(o); } }
    if (k >= np - 1) { const float *l = out->host; int best = 0; for (long i = 1; i < words; ++i) if (l[i] > l[best]) best = (int)i; id = best; printf("%d ", id); fflush(stdout); } }
  printf("\n%.1f ms per word\n", more > 1 ? sum / (more - 1) : 0); return 0; }
