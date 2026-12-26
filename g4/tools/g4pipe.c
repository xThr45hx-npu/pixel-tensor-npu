// g4pipe — sync vs async (queued) VII submission on the Tensor G4 NPU. Root.
// usage: g4pipe [-n calls] model.dgc0 [view_base.dgc0]
//   1. runs `model` n times synchronously, then queues n runs and waits once; compares time and output bytes
//   2. with view_base: 8 params buffers (copies of the template params) through views — sync (load, run, unload per call)
//      vs async (queue all loads, then all runs, then all unloads)
#include "npu_g4.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
static void fill(g4_buf *b, size_t n, int seed) { float *p = b->host; for (size_t e = 0; e < n / 4; e++) p[e] = (float)((int)((e * 7 + seed) % 17) - 8) / 8.0f; g4_flush(b); }
int main(int argc, char **argv) {
  int n = 32, c; while ((c = getopt(argc, argv, "n:")) != -1) if (c == 'n') n = atoi(optarg);
  if (optind >= argc) { fprintf(stderr, "usage: %s [-n calls] model.dgc0 [view_base.dgc0]\n", argv[0]); return 1; }
  if (n > 60) n = 60;
  g4_dev *d = g4_open(); if (!d) return 2; g4_clock_start();
  g4_model *m = g4_load_file(d, argv[optind]); if (!m) { printf("load: %s\n", g4_last_error(d)); return 3; }
  const g4_info *I = g4_model_info(m);
  g4_buf *in = g4_alloc(d, I->in[0].size), *out[60]; fill(in, I->in[0].size, 3);
  for (int i = 0; i < n; i++) { out[i] = g4_alloc(d, I->out[0].size); memset(out[i]->host, 0xAA, I->out[0].size); g4_flush(out[i]); }
  for (int w = 0; w < 5; w++) g4_run(d, m, &in, &out[0]);
  double best_s = 1e9, best_a = 1e9;
  for (int rep = 0; rep < 5; rep++) {
    double t = g4_now_ms(); for (int i = 0; i < n; i++) if (g4_run(d, m, &in, &out[0])) { printf("sync run: %s\n", g4_last_error(d)); return 4; }
    t = g4_now_ms() - t; if (t < best_s) best_s = t;
  }
  g4_invalidate(out[0]); uint8_t *ref = malloc(I->out[0].size); memcpy(ref, out[0]->host, I->out[0].size);
  for (int rep = 0; rep < 5; rep++) {
    for (int i = 0; i < n; i++) { memset(out[i]->host, 0xAA, I->out[0].size); g4_flush(out[i]); }
    double t = g4_now_ms(); int64_t last = -1;
    for (int i = 0; i < n; i++) if ((last = g4_submit_run(d, m, &in, &out[i])) < 0) { printf("submit: %s\n", g4_last_error(d)); return 5; }
    if (g4_wait_all(d)) { printf("wait: %s\n", g4_last_error(d)); return 6; }
    t = g4_now_ms() - t; if (t < best_a) best_a = t;
  }
  int bad = 0; for (int i = 0; i < n; i++) { g4_invalidate(out[i]); if (memcmp(out[i]->host, ref, I->out[0].size)) bad++; }
  printf("%s: %d calls  sync %.3f ms/call  queued %.3f ms/call  (%.2fx)  outputs %s\n", argv[optind], n, best_s / n, best_a / n, best_s / best_a,
         bad ? "DIFFER" : "identical");
  printf("  queue-full retries so far: %ld\n", g4_busy_count(d));
  if (optind + 1 < argc) {                     // views
    g4_model *b = g4_load_file(d, argv[optind + 1]); if (!b) { printf("load base: %s\n", g4_last_error(d)); return 7; }
    const g4_info *B = g4_model_info(b); size_t ps = 0; for (int i = 0; i < B->nseg; i++) if (strstr(B->seg[i].name, "params")) ps = B->seg[i].size;
    FILE *f = fopen(argv[optind + 1], "rb"); fseek(f, 0, SEEK_END); long fl = ftell(f); fseek(f, 0, SEEK_SET); uint8_t *img = malloc(fl); if (fread(img, 1, fl, f) != (size_t)fl) return 8; fclose(f);
    uint64_t po = 0; for (int i = 0; i < B->nseg; i++) if (strstr(B->seg[i].name, "params")) po = B->seg[i].off;
    enum { NV = 8 }; g4_buf *P[NV];
    for (int v = 0; v < NV; v++) { P[v] = g4_alloc(d, ps); memcpy(P[v]->host, img + B->wrapper + po, ps); g4_flush(P[v]); }
    g4_buf *bi = g4_alloc(d, B->in[0].size), *bo[NV]; fill(bi, B->in[0].size, 5);
    for (int v = 0; v < NV; v++) bo[v] = g4_alloc(d, B->out[0].size);
    g4_run(d, b, &bi, &bo[0]); g4_invalidate(bo[0]); uint8_t *vref = malloc(B->out[0].size); memcpy(vref, bo[0]->host, B->out[0].size);
    double bs = 1e9, ba = 1e9;
    for (int rep = 0; rep < 5; rep++) {
      double t = g4_now_ms();
      for (int v = 0; v < NV; v++) { g4_model *vm = g4_load_view(d, b, P[v]); if (!vm || g4_run(d, vm, &bi, &bo[v])) { printf("sync view: %s\n", g4_last_error(d)); return 9; } g4_unload(d, vm); }
      t = g4_now_ms() - t; if (t < bs) bs = t;
    }
    for (int rep = 0; rep < 5; rep++) {
      for (int v = 0; v < NV; v++) { memset(bo[v]->host, 0xAA, B->out[0].size); g4_flush(bo[v]); }
      double t = g4_now_ms(); g4_model *vm[NV]; int64_t ls[NV];
      for (int v = 0; v < NV; v++) if ((ls[v] = g4_submit_load_view(d, b, P[v], &vm[v])) < 0) { printf("submit load: %s\n", g4_last_error(d)); return 10; }
      for (int v = 0; v < NV; v++) { if (g4_finish_load(d, vm[v], ls[v])) { printf("load: %s\n", g4_last_error(d)); return 11; } if (g4_submit_run(d, vm[v], &bi, &bo[v]) < 0) return 12; }
      for (int v = 0; v < NV; v++) if (g4_submit_unload(d, vm[v]) < 0) return 13;
      if (g4_wait_all(d)) { printf("wait: %s\n", g4_last_error(d)); return 14; }
      t = g4_now_ms() - t; if (t < ba) ba = t;
    }
    int vb = 0; for (int v = 0; v < NV; v++) { g4_invalidate(bo[v]); if (memcmp(bo[v]->host, vref, B->out[0].size)) vb++; }
    printf("views %s: %d x (load+run+unload)  sync %.3f ms each  queued %.3f ms each  (%.2fx)  outputs %s\n", argv[optind + 1], NV, bs / NV, ba / NV,
           bs / ba, vb ? "DIFFER" : "identical");
  }
  printf("%s\n", g4_clock_stop()); g4_close(d); return 0;
}
