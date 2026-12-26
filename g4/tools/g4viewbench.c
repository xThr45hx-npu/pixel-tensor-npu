// g4viewbench.c: per-call params swap via g4_load_view (load -> run -> unload) vs a resident graph.
// usage: g4viewbench base.dgc0 paramsA.bin paramsB.bin x.bin outdir [iters=200]
#include "npu_g4.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static void *rd(const char *p, size_t *n) { FILE *f = fopen(p, "rb"); if (!f) { perror(p); exit(1); } fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
  void *b = malloc(*n); if (fread(b, 1, *n, f) != *n) exit(1); fclose(f); return b; }
int main(int argc, char **argv) {
  if (argc < 6) { fprintf(stderr, "usage: %s base.dgc0 paramsA paramsB x.bin outdir [iters]\n", argv[0]); return 1; }
  int it = argc > 6 ? atoi(argv[6]) : 200; size_t na, nb, nx; void *A = rd(argv[2], &na), *B = rd(argv[3], &nb), *x = rd(argv[4], &nx);
  g4_dev *d = g4_open(); if (!d) return 2; g4_clock_start();
  g4_model *base = g4_load_file(d, argv[1]); if (!base) { printf("load: %s\n", g4_last_error(d)); return 3; }
  const g4_info *I = g4_model_info(base);
  int io = getenv("VB_IO_PARAMS") != NULL;   /* map params like I/O buffers (36-bit window) */
  g4_buf *pa = io ? g4_alloc(d, na) : g4_alloc_param(d, na), *pb = io ? g4_alloc(d, nb) : g4_alloc_param(d, nb), *in = g4_alloc(d, I->in[0].size), *out = g4_alloc(d, I->out[0].size);
  memcpy(pa->host, A, na); memcpy(pb->host, B, nb); g4_flush(pa); g4_flush(pb); memcpy(in->host, x, nx < in->size ? nx : in->size); g4_flush(in);
  double t0 = g4_now_ms(); for (int i = 0; i < it; i++) if (g4_run(d, base, &in, &out)) { printf("run: %s\n", g4_last_error(d)); return 4; }
  double tres = (g4_now_ms() - t0) / it;
  double tl = 0, tr = 0, tu = 0;
  for (int i = 0; i < it; i++) {
    double a = g4_now_ms(); g4_model *v = g4_load_view(d, base, (i & 1) ? pb : pa); if (!v) { printf("view %d: %s\n", i, g4_last_error(d)); return 5; }
    double b = g4_now_ms(); if (g4_run(d, v, &in, &out)) { printf("run view: %s\n", g4_last_error(d)); return 6; }
    double c = g4_now_ms(); g4_unload(d, v); double e = g4_now_ms(); tl += b - a; tr += c - b; tu += e - c;
    if (i >= it - 2) { g4_invalidate(out); char fn[512]; snprintf(fn, sizeof fn, "%s/view_%c.bin", argv[5], (i & 1) ? 'B' : 'A');
      FILE *f = fopen(fn, "wb"); fwrite(out->host, 1, I->out[0].size, f); fclose(f); }
  }
  printf("resident run %.3f ms/call | view: load %.3f + run %.3f + unload %.3f = %.3f ms/call (%d iters, %d loads -> slots recycled)\n",
         tres, tl / it, tr / it, tu / it, (tl + tr + tu) / it, it, it);
  g4_unload(d, base); printf("%s\n", g4_clock_stop()); g4_close(d); return 0;
}
