// g4tfl — load and run the TPU programs of a compiled Google Tensor (G3/G4) tflite with libnpu_g4.
//
// A compiled tflite (or the container a .litertlm bundles) holds one subgraph per entry point, each a single
// edgetpu custom op: its custom options are the DGC0 descriptor and its constant inputs are the program's external
// segments ("darwinn_external_parameter_k": a 0x100-byte header, payload size at byte 248, then the payload). The
// whole file is copied into one TPU buffer, so a segment shared by several subgraphs (weights) is there once.
//
// usage: g4tfl FILE [OFFSET SIZE] [-n RUNS]    (OFFSET/SIZE: where the tflite sits inside FILE, e.g. a .litertlm)
#include "g4_tflite.h"

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

int main(int argc, char **argv) {
  if (argc < 2) { fprintf(stderr, "usage: %s FILE [OFFSET SIZE] [-n RUNS]\n", argv[0]); return 2; }
  size_t off = 0, size = 0; int runs = 10;
  int a = 2; if (argc > 3 && argv[2][0] != '-') { off = strtoull(argv[2], 0, 0); size = strtoull(argv[3], 0, 0); a = 4; }
  for (; a < argc; a++) if (!strcmp(argv[a], "-n") && a + 1 < argc) runs = atoi(argv[++a]);
  int fd = open(argv[1], O_RDONLY); if (fd < 0) { perror(argv[1]); return 1; }
  struct stat st; fstat(fd, &st); if (!size) size = (size_t)st.st_size - off;

  double t0 = g4_now_ms();
  g4_dev *d = g4_open(); if (!d) return 1;
  g4_buf *all = g4_alloc_param(d, size); if (!all) { fprintf(stderr, "alloc %zu: %s\n", size, g4_last_error(d)); return 1; }
  for (size_t done = 0; done < size; ) {
    ssize_t r = pread(fd, (uint8_t *)all->host + done, size - done, (off_t)(off + done));
    if (r <= 0) { perror("read"); return 1; }
    done += (size_t)r;
  }
  printf("open + copy %zu MB: %.0f ms\n", size >> 20, g4_now_ms() - t0);

  g4_flush(all);
  static g4_tfl_prog P[8]; int np = g4_tfl_programs(all->host, size, all->va, P, 8);
  if (np <= 0) { fprintf(stderr, "not a compiled tflite\n"); return 1; }
  g4_model *M[8]; g4_buf *in[8][G4_MAX_IO], *out[8][G4_MAX_IO];
  for (int i = 0; i < np; i++) {
    t0 = g4_now_ms();
    M[i] = g4_load_ext(d, P[i].dgc, P[i].ndgc, P[i].ext_va, P[i].n_ext);
    if (!M[i]) { fprintf(stderr, "%s: load: %s\n", P[i].name, g4_last_error(d)); return 1; }
    const g4_info *I = g4_model_info(M[i]);
    printf("%s: %d segments, %d in, %d out, cluster %u, token 0x%llx, load %.1f ms\n", P[i].name, P[i].n_ext, I->nin,
           I->nout, I->cluster, (unsigned long long)g4_model_token(M[i]), g4_now_ms() - t0);
    if (getenv("G4_VERBOSE")) {
      for (int k = 0; k < I->nin; k++) printf("  in  %2d %-40s %9u @%u\n", k, I->in[k].name, I->in[k].size, I->in[k].layer_off);
      for (int k = 0; k < I->nout; k++) printf("  out %2d %-40s %9u @%u\n", k, I->out[k].name, I->out[k].size, I->out[k].layer_off);
    }
    for (int k = 0; k < I->nin; k++) if (!(in[i][k] = g4_alloc(d, I->in[k].size))) { fprintf(stderr, "alloc in\n"); return 1; }
    for (int k = 0; k < I->nout; k++) if (!(out[i][k] = g4_alloc(d, I->out[k].size))) { fprintf(stderr, "alloc out\n"); return 1; }
  }
  for (int i = 0; i < np; i++) {
    double best = 1e9, sum = 0;
    for (int r = 0; r < runs; r++) {
      t0 = g4_now_ms();
      if (g4_run(d, M[i], in[i], out[i])) { fprintf(stderr, "%s: run %d: %s\n", P[i].name, r, g4_last_error(d)); return 1; }
      double t = g4_now_ms() - t0; sum += t; if (t < best) best = t;
    }
    printf("%s: %d runs, avg %.2f ms, best %.2f ms\n", P[i].name, runs, sum / runs, best);
  }
  for (int i = 0; i < np; i++) g4_unload(d, M[i]);
  g4_close(d);
  return 0;
}
