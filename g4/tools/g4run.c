// g4run — run DGC0 models on the Tensor G4 NPU through libnpu_g4. With root: fully raw, no vendor libs; without: over Google's Tachyon service.
// usage: g4run [-n iters] [-o outdir] [-x value] [-i in0.bin] [-I prefix] model.dgc0 [...]   (-I: input j <- <prefix>.in<j>.bin)   (-x: fill f32 inputs with value; -i: raw bytes for input 0)
// Inputs use the same deterministic pattern as g4probe2 (the vendor-library oracle): in[i][k] = ((7k + 3i) % 17 - 8) / 8.
// Outputs are written to <outdir>/r_<model>_<j>.bin for byte comparison with the oracle's v_<model>_<j>.bin.
#include "npu_g4.h"
#include <libgen.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
static unsigned long long tpu(void) {
  FILE *f = fopen("/sys/devices/platform/1a000000.rio/tpu_active_cycle_count", "r"); unsigned long long v = 0;
  if (f) { if (fscanf(f, "%llu", &v) != 1) v = 0; fclose(f); } return v;
}
int main(int argc, char **argv) {
  g4_main_env(argv);
  int iters = 1, c, xset = 0, sweep = 0, rr = 0; float xv = 0; const char *od = ".", *infile = NULL, *inpre = NULL;
  while ((c = getopt(argc, argv, "n:o:x:i:I:SR")) != -1) {
    if (c == 'R') { rr = 1; continue; }
    if (c == 'I') { inpre = optarg; continue; }   // -I prefix: input j from <prefix>.in<j>.bin
    if (c == 'i') { infile = optarg; continue; }
    if (c == 'S') { sweep = 1; continue; }
    if (c == 'n') iters = atoi(optarg); else if (c == 'o') od = optarg; else if (c == 'x') { xset = 1; xv = strtof(optarg, 0); } else return 1;
  }
  if (optind >= argc) { fprintf(stderr, "usage: %s [-n iters] [-o outdir] model.dgc0 ...\n", argv[0]); return 1; }
  double t0 = g4_now_ms(); g4_dev *d = g4_open(); if (!d) return 2;
  printf("g4_open %.1f ms  fw %u.%u.%u.%u\n", g4_now_ms() - t0, g4_fw_version(d, 0), g4_fw_version(d, 1), g4_fw_version(d, 2), g4_fw_version(d, 3));
  int nm = argc - optind, rc = 0; g4_model *M[16]; if (nm > 16) nm = 16;
  for (int k = 0; k < nm; k++) {
    t0 = g4_now_ms(); M[k] = g4_load_file(d, argv[optind + k]);
    if (!M[k]) { printf("LOAD FAIL %s: %s\n", argv[optind + k], g4_last_error(d)); rc = 3; continue; }
    const g4_info *I = g4_model_info(M[k]);
    printf("load %-40s %.1f ms  token 0x%llx  %d in / %d out, %d seg, cluster %u\n", basename(argv[optind + k]), g4_now_ms() - t0,
           (unsigned long long)g4_model_token(M[k]), I->nin, I->nout, I->nseg, I->cluster);
  }
  if (rr) {   // -R: round-robin — every iteration runs each loaded model once (program switch per call, like an LLM layer stack)
    g4_buf *RI[16][G4_MAX_IO], *RO[16][G4_MAX_IO]; int ok = 1;
    for (int k = 0; k < nm && ok; k++) {
      if (!M[k]) { ok = 0; break; } const g4_info *I = g4_model_info(M[k]);
      for (int i = 0; i < I->nin; i++) { RI[k][i] = g4_alloc(d, I->in[i].size); float *p = RI[k][i]->host; for (size_t e = 0; e < I->in[i].size / 4; e++) p[e] = 0.1f; g4_flush(RI[k][i]); }
      for (int i = 0; i < I->nout; i++) RO[k][i] = g4_alloc(d, I->out[i].size);
    }
    g4_clock_start(); unsigned long long c0 = tpu(); double t0r = g4_now_ms(), best = 1e9; int bad = 0;
    for (int it = 0; it < iters && ok && !bad; it++) {
      double tr = g4_now_ms();
      for (int k = 0; k < nm && !bad; k++) bad = g4_run(d, M[k], RI[k], RO[k]);
      tr = g4_now_ms() - tr; if (tr < best) best = tr;
    }
    double tot = g4_now_ms() - t0r; unsigned long long c1 = tpu(); const char *ck = g4_clock_stop();
    if (bad) printf("RR FAIL: %s\n", g4_last_error(d));
    else printf("round-robin %d models x %d rounds: %.3f ms/round avg (best %.3f), %.3f ms/call avg, TPU cycles %llu, %s\n", nm, iters, tot / iters, best,
                tot / iters / nm, c1 - c0, ck);
    for (int k = 0; k < nm; k++) if (M[k]) g4_unload(d, M[k]);
    g4_close(d); return bad ? 5 : 0;
  }
  for (int k = 0; k < nm; k++) {
    if (!M[k]) continue; const g4_info *I = g4_model_info(M[k]);
    g4_buf *in[G4_MAX_IO], *out[G4_MAX_IO];
    for (int i = 0; i < I->nin; i++) {
      in[i] = g4_alloc(d, I->in[i].size); if (!in[i]) { printf("alloc: %s\n", g4_last_error(d)); return 4; }
      float *p = in[i]->host; for (size_t e = 0; e < I->in[i].size / 4; e++) p[e] = xset ? xv : (float)((int)((e * 7 + i * 3) % 17) - 8) / 8.0f;
      if (inpre) { char fn2[512]; snprintf(fn2, sizeof fn2, "%s.in%d.bin", inpre, i); FILE *fi = fopen(fn2, "rb");
        if (!fi) printf("warning: no %s\n", fn2); else { size_t got = fread(in[i]->host, 1, I->in[i].size, fi); fclose(fi); if (got != I->in[i].size) printf("warning: %s gave %zu of %u B\n", fn2, got, I->in[i].size); } }
      if (i == 0 && infile) { FILE *fi = fopen(infile, "rb"); if (fi) { size_t got = fread(in[i]->host, 1, I->in[i].size, fi); fclose(fi); if (got != I->in[i].size) printf("warning: %s gave %zu of %u B\n", infile, got, I->in[i].size); } }
      g4_flush(in[i]);
    }
    for (int i = 0; i < I->nout; i++) {
      out[i] = g4_alloc(d, I->out[i].size); if (!out[i]) { printf("alloc: %s\n", g4_last_error(d)); return 4; }
      memset(out[i]->host, 0xAA, I->out[i].size); g4_flush(out[i]);
    }
    if (sweep) {   // -S: one-hot sweep of f32 input 0 -> <outdir>/s_<model>.bin = [K][out0 bytes]
      char bn2[256]; snprintf(bn2, sizeof bn2, "%s", argv[optind + k]); char *b2 = basename(bn2); char *dt = strrchr(b2, '.'); if (dt) *dt = 0;
      char fn[512]; snprintf(fn, sizeof fn, "%s/s_%s.bin", od, b2); FILE *fs = fopen(fn, "wb"); int K = (int)(I->in[0].size / 4), bad = 0;
      // SWEEP_K: sweep only the first K input elements (row 0 of a batched model); SWEEP_W: write only the first W output bytes
      size_t W = I->out[0].size; if (getenv("SWEEP_K") && atoi(getenv("SWEEP_K")) > 0 && atoi(getenv("SWEEP_K")) < K) K = atoi(getenv("SWEEP_K"));
      if (getenv("SWEEP_W") && atol(getenv("SWEEP_W")) > 0 && (size_t)atol(getenv("SWEEP_W")) < W) W = (size_t)atol(getenv("SWEEP_W"));
      double t0 = g4_now_ms();
      for (int e = 0; e < K && !bad; e++) {
        float *p = in[0]->host; memset(p, 0, I->in[0].size); p[e] = 1.0f; g4_flush(in[0]);
        bad = g4_run(d, M[k], in, out); g4_invalidate(out[0]); fwrite(out[0]->host, 1, W, fs);
      }
      fclose(fs); printf("sweep %s: %d columns in %.1f ms -> %s%s%s\n", b2, K, g4_now_ms() - t0, fn, bad ? "  FAIL: " : "", bad ? g4_last_error(d) : "");
      for (int i = 0; i < I->nin; i++) g4_buf_free(d, in[i]);
      for (int i = 0; i < I->nout; i++) g4_buf_free(d, out[i]);
      continue;
    }
    g4_clock_start(); unsigned long long c0 = tpu(); double best = 1e9, sum = 0; int bad = 0;
    for (int it = 0; it < iters && !bad; it++) {
      double t = g4_now_ms(); bad = g4_run(d, M[k], in, out); t = g4_now_ms() - t; sum += t; if (t < best) best = t;
    }
    unsigned long long c1 = tpu(); const char *ck = g4_clock_stop();
    char bn[256]; snprintf(bn, sizeof bn, "%s", argv[optind + k]); char *b = basename(bn); char *dot = strrchr(b, '.'); if (dot) *dot = 0;
    if (bad) { printf("RUN FAIL %s: %s\n", b, g4_last_error(d)); rc = 5; }
    else {
      printf("run  %-40s %d iters  best %.3f ms  avg %.3f ms  TPU cycles %llu  %s  retval 0x%llx\n", b, iters, best, sum / iters, c1 - c0, ck,
             (unsigned long long)g4_last_retval(d));
      for (int i = 0; i < I->nout; i++) {
        g4_invalidate(out[i]); char fn[512]; snprintf(fn, sizeof fn, "%s/r_%s_%d.bin", od, b, i);
        FILE *f = fopen(fn, "wb"); if (f) { fwrite(out[i]->host, 1, I->out[i].size, f); fclose(f); }
        float *o = out[i]->host; printf("     out[%d] %s first: %g %g %g %g\n", i, fn, o[0], o[1], o[2], o[3]);
      }
    }
    for (int i = 0; i < I->nin; i++) g4_buf_free(d, in[i]);
    for (int i = 0; i < I->nout; i++) g4_buf_free(d, out[i]);
  }
  for (int k = 0; k < nm; k++) if (M[k]) g4_unload(d, M[k]);
  g4_close(d); return rc;
}
