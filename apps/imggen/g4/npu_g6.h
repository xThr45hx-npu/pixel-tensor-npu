// The few libnpu_g6 calls sd_gen.c uses, on top of libnpu_g4 (Tensor G4): a program directory holds program.dgc0.
#pragma once
#include <stdio.h>
#include <stdlib.h>
#include "npu_g4.h"
#include <string.h>
#include <unistd.h>
typedef g4_dev g6_dev; typedef g4_buf g6_buf;
// A program directory holds program.dgc0, or a model cut into p00.dgc0, p01.dgc0, ... whose tensors are linked by name:
// x0, x1, .. are the model's inputs, y0, .. its outputs, everything else passes from piece to piece in NPU memory.
#define NPIECE 64
typedef struct { int n, nx, ny; g4_model *m[NPIECE]; g4_buf *in[NPIECE][G4_MAX_IO], *out[NPIECE][G4_MAX_IO]; int xi[NPIECE][G4_MAX_IO], yo[NPIECE][G4_MAX_IO];
  size_t xs[8], ys[8]; struct { char name[64]; g4_buf *b; } t[512]; int nt;
  int voc, dim; float *es; signed char *eq; g4_buf *eb; } g6_prog;   // text encoder: token table (tokemb.bin) applied here, the program takes embeddings
static g4_dev *g6__d;
#ifdef __ANDROID__
__attribute__((constructor)) static void g6__env(int argc, char **argv) { (void)argc; g4_main_env(argv); }   // without root: see g4_main_env
#endif
static void g6__clock(void) { fprintf(stderr, "[sd_gen] %s\n", g4_clock_stop()); }
static inline g6_dev *g6_open(int mps) {   // on Android the library itself asks for full speed while it works; the environment overrides
#ifndef __ANDROID__
  char v[8]; snprintf(v, sizeof v, "%d", mps); setenv("G4_WL_TPU", v, 0); setenv("G4_WL_MEM", v, 0); setenv("G4_PSTATE", v, 0);
#endif
  (void)mps; return g6__d = g4_open();
}
static inline g6_prog *g6_load(g6_dev *d, const char *dir) {
  g6_prog *P = calloc(1, sizeof *P); char p[1100]; snprintf(p, sizeof p, "%s/program.dgc0", dir); int one = access(p, R_OK) == 0;
  for (;;) {
    if (!one) { snprintf(p, sizeof p, "%s/p%02d.dgc0", dir, P->n); if (access(p, R_OK)) break; }
    g4_model *m = g4_load_file(d, p); if (!m) { fprintf(stderr, "%s: %s\n", p, g4_last_error(d)); return NULL; }
    const g4_info *I = g4_model_info(m); int k = P->n++; P->m[k] = m;
    for (int io = 0; io < 2; io++) for (int i = 0; i < (io ? I->nout : I->nin); i++) {
      const g4_tensor *t = io ? &I->out[i] : &I->in[i]; int e = one ? i : t->name[0] == (io ? 'y' : 'x') ? atoi(t->name + 1) : -1;
      (io ? P->yo : P->xi)[k][i] = e;
      if (e >= 0) { if (e >= 8) return NULL; (io ? P->ys : P->xs)[e] = t->size; int *c = io ? &P->ny : &P->nx; if (e >= *c) *c = e + 1; continue; }
      int j = 0; while (j < P->nt && strcmp(P->t[j].name, t->name)) j++;
      if (j == P->nt) {
        if (!io) { fprintf(stderr, "%s: nothing before it makes %s\n", p, t->name); return NULL; }
        if (P->nt == 512 || !(P->t[j].b = g4_alloc(d, t->size))) return NULL;
        snprintf(P->t[j].name, 64, "%s", t->name); P->nt++;
      }
      (io ? P->out : P->in)[k][i] = P->t[j].b;
    }
    if (one) break;
  }
  if (!P->n) { fprintf(stderr, "%s: no program\n", dir); return NULL; }
  snprintf(p, sizeof p, "%s/tokemb.bin", dir); FILE *f = fopen(p, "rb"); int hd[2];
  if (f) {
    if (fread(hd, 4, 2, f) != 2) return NULL;
    if (hd[0] <= 0 || hd[1] <= 0 || hd[0] > 1 << 24 || hd[1] > 1 << 16) { fprintf(stderr, "%s: not a word table\n", p); return NULL; }
    P->voc = hd[0]; P->dim = hd[1]; size_t n = (size_t)P->voc * P->dim; P->es = malloc(4 * (size_t)P->voc); P->eq = malloc(n);
    if (fread(P->es, 4, P->voc, f) != (size_t)P->voc || fread(P->eq, 1, n, f) != n || !(P->eb = g4_alloc(d, P->xs[0]))) return NULL;
    fclose(f); P->xs[0] = P->xs[0] / P->dim;   // the caller passes int32 token IDs
  }
  return P;
}
static inline void *g6_bind(g6_dev *d, g6_prog *p, void *o) { (void)d; (void)o; return p; }
static inline size_t g6_in_size(void *g, int i) { return ((g6_prog *)g)->xs[i]; }
static inline size_t g6_out_size(void *g, int i) { return ((g6_prog *)g)->ys[i]; }
static inline g6_buf *g6_alloc(g6_dev *d, size_t n) { return g4_alloc(d, n); }
static inline void g6_flush(g6_buf *b) { g4_flush(b); }
static inline void g6_invalidate(g6_buf *b) { g4_invalidate(b); }
static inline double g6_now_ms(void) { return g4_now_ms(); }
static inline void *g6_submit(g6_dev *d, void *g, g6_buf **in, int nin, g6_buf **out, int nout) { static int once; if (!once++) { g4_clock_start(); atexit(g6__clock); }   // runs the pieces in order; wait is a no-op
  g6_prog *P = g; (void)nin; (void)nout; g4_buf *ein[1];
  if (P->eq) {
    const int *id = in[0]->host; float *o = P->eb->host;
    for (size_t k = 0; k < P->xs[0] / 4; k++) if (id[k] < 0 || id[k] >= P->voc) { fprintf(stderr, "word %d is not in tokemb.bin (%d words)\n", id[k], P->voc); return NULL; }
    for (size_t k = 0; k < P->xs[0] / 4; k++) for (int j = 0; j < P->dim; j++) o[k * P->dim + j] = P->eq[(size_t)id[k] * P->dim + j] * P->es[id[k]];
    g4_flush(P->eb); ein[0] = P->eb; in = ein;
  }
  static int prof = -1; if (prof < 0) prof = getenv("SD_PROF") != NULL;
  for (int k = 0; k < P->n; k++) {
    const g4_info *I = g4_model_info(P->m[k]);
    for (int i = 0; i < I->nin; i++) if (P->xi[k][i] >= 0) P->in[k][i] = in[P->xi[k][i]];
    for (int i = 0; i < I->nout; i++) if (P->yo[k][i] >= 0) P->out[k][i] = out[P->yo[k][i]];
    double t = g4_now_ms();
    if (g4_run(d, P->m[k], P->in[k], P->out[k])) { fprintf(stderr, "piece %d: %s\n", k, g4_last_error(d)); return NULL; }
    if (prof) fprintf(stderr, "    piece %d: %.1f ms\n", k, g4_now_ms() - t);
  }
  return g;
}
static inline int g6_wait(void *r) { return r ? 0 : -1; }
