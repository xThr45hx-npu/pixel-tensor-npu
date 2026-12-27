// leak_test FOLDER [ROUNDS] : needs the NPU. Loads, binds, runs, unbinds and unloads the same split program (a folder made by tools/aot/split_dgc0.py) ROUNDS times in one process: memory, NPU memory and open files
// must stay flat, also when loading fails half way. G6_TRANSPORT=tachyon: the way without root.   clang -O2 -I../core/include -o leak_test leak_test.c -ldl -lm
#include "count_allocs.h"
#include "../core/src/npu_g6.c"
#include <dirent.h>
static long long dmabuf; static int nfd;                        // open files, and the bytes of the dma-bufs among them
static void look(void) {
  nfd = 0; dmabuf = 0; DIR *d = opendir("/proc/self/fd"); for (struct dirent *e; d && (e = readdir(d));) { if (e->d_name[0] == '.') continue; ++nfd; char p[80], l[256], t[128] = ""; snprintf(p, sizeof p, "/proc/self/fd/%s", e->d_name); ssize_t n = readlink(p, t, sizeof t - 1); if (n < 0 || !strstr(t, "dmabuf")) continue;
    snprintf(p, sizeof p, "/proc/self/fdinfo/%s", e->d_name); FILE *f = fopen(p, "r"); while (f && fgets(l, sizeof l, f)) if (!strncmp(l, "size:", 5)) dmabuf += atoll(l + 5); if (f) fclose(f); }
  if (d) closedir(d);
}
static long stat_kb(const char *k) { long v = 0; char l[200]; FILE *f = fopen(k[0] == 'V' ? "/proc/self/status" : "/proc/meminfo", "r"); while (f && fgets(l, sizeof l, f)) if (!strncmp(l, k, strlen(k))) v = atol(l + strlen(k)); if (f) fclose(f); return v; }
static int nin, nout; static size_t sz[2][64];
static void ports(const char *dir) { char p[600], l[512]; snprintf(p, sizeof p, "%s/io.txt", dir); FILE *f = fopen(p, "r"); while (f && fgets(l, sizeof l, f)) { nin += !!strstr(l, " in["); nout += !!strstr(l, " out["); } if (f) fclose(f); }
static g6_dev *D;
static int once(const char *dir, unsigned long long *sum) {
  g6_prog *p = g6_load(D, dir); void *g = p ? g6_bind(D, p, NULL) : NULL; if (!g) return 1; g6_buf *in[64], *out[64];
  for (int i = 0; i < nin; ++i) { sz[0][i] = g6_in_size(g, i); in[i] = g6_alloc(D, sz[0][i]); for (size_t k = 0; k < sz[0][i] / 4; ++k) ((float *)in[i]->host)[k] = (float)((k * 7 + (size_t)i) % 13) * 0.05f; g6_flush(in[i]); }
  for (int i = 0; i < nout; ++i) { sz[1][i] = g6_out_size(g, i); out[i] = g6_alloc(D, sz[1][i]); memset(out[i]->host, 0, sz[1][i]); g6_flush(out[i]); }
  void *r = g6_submit(D, g, in, nin, out, nout); const int e = !r || g6_wait(r); unsigned long long h = 1469598103934665603ull; for (int i = 0; i < nout; ++i) { g6_invalidate(out[i]); for (size_t k = 0; k < sz[1][i]; ++k) h = (h ^ ((unsigned char *)out[i]->host)[k]) * 1099511628211ull; } *sum = h;
  g6_unbind(D, g); g6_unload(D, p); for (int i = 0; i < nin; ++i) g6_buf_free(in[i]); for (int i = 0; i < nout; ++i) g6_buf_free(out[i]); return e;
}
int main(int c, char **v) {
  if (c < 2) return 2; setvbuf(stdout, NULL, _IOLBF, 0); setenv("G6_NOLOCK", "1", 0); const int R = c > 2 ? atoi(v[2]) : 50; int bad = 0; ports(v[1]); if (!(D = g6_open(5))) return 2; unsigned long long s0 = 0, s; long l0 = 0, r0 = 0, m0 = 0; int f0 = 0; long long d0 = 0;
  for (int k = 0; k < R; ++k) { if (once(v[1], &s)) { printf("round %d failed\n", k); return 1; } if (!k) s0 = s; bad += s != s0;
    if (k == 1 || k == R - 1) { look(); const long r = stat_kb("VmRSS:") / 1024, m = stat_kb("MemAvailable:") / 1024; printf("after %2d rounds: %3d open files, %6.1f MB of NPU buffers, %5ld blocks, %4ld MB resident, %5ld MB free on the phone\n", k + 1, nfd, (double)dmabuf / 1048576, live, r, m);
      if (k == 1) { l0 = live; r0 = r; f0 = nfd; d0 = dmabuf; m0 = m; } else { const int leak = nfd > f0 || dmabuf > d0 || live > l0 || r > r0 + 20; bad += leak; printf("%s: %+d files, %+.1f MB of NPU buffers, %+ld blocks, %+ld MB resident, %+ld MB free\n", leak ? "PILES UP" : "flat", nfd - f0, (double)(dmabuf - d0) / 1048576, live - l0, r - r0, m - m0); } } }
  // loading that fails half way: every folder lacks something
  char t[] = "/data/data/com.termux/files/usr/tmp/leakXXXXXX", a[700], b[700]; if (!mkdtemp(t)) return 2; static const char *W[] = { "empty folder", "no p2.bin", "desc.bin is junk", "program.dgc0 is empty" }; if (!freopen("/dev/null", "w", stderr)) return 2;
  for (int w = 0; w < 4; ++w) { if (w == 1) for (int i = 0; i < 3; ++i) { static const char *n[] = { "desc.bin", "p0.bin", "p3.bin" }; snprintf(b, sizeof b, "%s/%s", t, n[i]); snprintf(a, sizeof a, "%s/%s", v[1], n[i == 2 ? 1 : i]); if (symlink(a, b)) return 2; }
    if (w >= 2) { static const char *n[] = { "desc.bin", "p0.bin", "p3.bin", "program.dgc0" }; for (int i = 0; i < 4; ++i) { snprintf(b, sizeof b, "%s/%s", t, n[i]); remove(b); } snprintf(b, sizeof b, "%s/%s", t, w == 2 ? "desc.bin" : "program.dgc0"); FILE *f = fopen(b, "wb"); if (w == 2) fputs("junk junk junk junk", f); fclose(f); }
    look(); const long l = live, fl = files; const int f1 = nfd; const long long d1 = dmabuf; int ok = 0; for (int k = 0; k < R; ++k) { g6_prog *p = g6_load(D, t); if (p) { ++ok; g6_unload(D, p); } } look();
    const int leak = live > l || nfd > f1 || dmabuf > d1 || files > fl; bad += leak; printf("%-22s loaded %2d of %d, %s: %+ld blocks, %+d files, %+.1f MB of NPU buffers\n", W[w], ok, R, leak ? "PILES UP" : "flat", live - l, nfd - f1, (double)(dmabuf - d1) / 1048576); }
  snprintf(b, sizeof b, "%s/program.dgc0", t); remove(b); remove(t); printf(bad ? "FAILED %d\n" : "PASS\n", bad); return bad != 0;
}
