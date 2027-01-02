// TEST ONLY: runs a language model made by lm_pack.py with our own library: the prompt's numbers, then always the most likely next word. With a second list (T words per call) the prompt is read in chunks,
// all but its last word; LM_NOBATCH=1 reads it word by word instead.
// usage: lm_run DIR NEW_WORDS ID ID ...     G6_TRANSPORT=tachyon: through Google's service.  LM_FROM=N: positions start at N.  LM_ONLY=i: load and call only piece i (for G6_TACHYON_DUMP; its lists become the entries f0, f1)
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include "npu_g6.h"
double g6_now_ms(void);
enum { MP = 16 };
static g6_dev *d; static void *b[2][MP]; static g6_buf *out[2][MP], *word, *st, *pos; static int np;
static int run(int list) { for (int i = 0; i < np; ++i) { if (!b[list][i]) continue; g6_buf *in[3] = { i && b[list][i - 1] ? out[list][i - 1] : word, st, pos }; void *q = g6_submit(d, b[list][i], in, 3, &out[list][i], 1); if (!q || g6_wait(q)) return 1; } return 0; }
int main(int c, char **v) {
  char p[900]; long state = 0, words = 0; int nl = 0, T = 1; snprintf(p, sizeof p, "%s/lm.txt", v[1]); FILE *f = fopen(p, "r"); if (!f || fscanf(f, "lists %d pieces %d state_bytes %ld words %ld list 0 words_per_call 1 mask %*d", &nl, &np, &state, &words) != 4 || np < 1 || np > MP || nl < 1 || nl > 2) { puts("lm.txt?"); return 2; }
  if (nl > 1 && fscanf(f, " list 1 words_per_call %d", &T) != 1) { puts("lm.txt: second list?"); return 2; } fclose(f);
  const int only = getenv("LM_ONLY") ? atoi(getenv("LM_ONLY")) : -1, from = getenv("LM_FROM") ? atoi(getenv("LM_FROM")) : 0, chunks = nl > 1 && !getenv("LM_NOBATCH"); d = g6_open(6); if (!d) return 2;
  for (int i = 0; i < np; ++i) { if (only >= 0 && i != only) continue; snprintf(p, sizeof p, "%s/p1_%d.bin", v[1], i); f = fopen(p, "rb"); if (!f) { puts("weights?"); return 2; } fseek(f, 0, SEEK_END); const long wb = ftell(f); rewind(f); g6_buf *w = g6_alloc(d, (size_t)wb); if (!w || fread(w->host, 1, (size_t)wb, f) != (size_t)wb) { puts("weights do not load"); return 2; } fclose(f); g6_flush(w);
    for (int k = 0; k < nl; ++k) { snprintf(p, sizeof p, "%s/l%dp%d", v[1], k, i); g6_prog *pr = g6_load(d, p); b[k][i] = pr ? g6_bind_buf(d, pr, w) : NULL; if (!b[k][i]) { printf("list %d piece %d does not load\n", k, i); return 2; } out[k][i] = g6_alloc(d, (size_t)(i == np - 1 ? (words * 4 + 4095) / 4096 * 4096 : 4096)); } }
  word = g6_alloc(d, 4096); st = g6_alloc(d, (size_t)state); pos = g6_alloc(d, 4096); memset(word->host, 0, 4096); memset(pos->host, 0, 4096); memset(st->host, 0, (size_t)state); g6_flush(st);
  const int more = atoi(v[2]), n = c - 3; float *W = word->host, *P = pos->host; double sum = 0, tp = 0; printf("transport %d, %d list(s), %d piece(s), state %ld MB, %d prompt words%s\n", g6_transport(d), nl, np, state >> 20, n, chunks ? ", read in chunks" : "");
  if (only >= 0) { P[0] = 1e9f; g6_flush(pos); g6_flush(word); printf("piece %d alone, position past the end: %s\n", only, run(0) ? "FAILED" : "ran"); return 0; }
  int at = 0; double t0 = g6_now_ms();
  if (chunks) for (; at + 1 < n; ) { int k = n - 1 - at < T ? n - 1 - at : T; memset(W, 0, 4096); memset(P, 0, 4096); for (int j = 0; j < k; ++j) { W[j] = (float)atoi(v[3 + at + j]); P[j] = (float)(from + at + j); } g6_flush(word); g6_flush(pos); if (run(1)) { printf("chunk at %d failed\n", at); return 1; } at += k; }
  int id = 0; for (int k = at; k < n + more - 1; ++k) { if (k < n) id = atoi(v[3 + k]); memset(W, 0, 4096); memset(P, 0, 4096); W[0] = (float)id; P[0] = (float)(k + from); g6_flush(word); g6_flush(pos); const double t1 = g6_now_ms();
    if (run(0)) { printf("\ncall %d failed\n", k); return 1; } g6_invalidate(out[0][np - 1]); if (k == n - 1) tp = g6_now_ms() - t0; if (k >= n) sum += g6_now_ms() - t1;
    if (k >= n - 1) { const float *l = out[0][np - 1]->host; int best = 0; for (long i = 1; i < words; ++i) if (l[i] > l[best]) best = (int)i; id = best; printf("%d ", id); fflush(stdout); } }
  printf("\nprompt %.0f ms (%.1f ms per word), then %.1f ms per word\n", tp, tp / (n ? n : 1), more > 1 ? sum / (more - 1) : 0); return 0; }
