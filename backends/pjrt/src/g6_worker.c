// g6_worker.c: the NPU's side of the PJRT plug-in. Takes StableHLO programs over a socket, writes the NPU's instructions for them with our own JIT
// (shlo2g.c -> backends/pytorch/g6_graph.c -> kernels/jit), keeps them loaded and runs them on the G6 through libnpu_g6. No compiler of Google's, and no
// calculation on the CPU: a step that is not built is an error with its name.
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>
#include "npu_g6.h"
#include "wire.h"
#include "shlo2g.h"
#include "../../pytorch/g6_graph.h"
const char *g6_last_error(void) __attribute__((weak));                                              // not in every version of the library
typedef struct { g6_meta m; g6_graph *jit; char *map, dir[512]; int64_t at[G6_MAXIO]; int place[G6_MAXIO], weights, builds, runs, saved; size_t wbytes; uint64_t steps, key; } prog;   // wbytes: size of w.bin, steps / key: hashes of g.json and w.bin; runs: since the last packing; at: place of a weight in w.bin (values); place: number of an input in the NPU program, -1 = not used; builds: how often the weights were packed
static prog P[256]; static int nprog; static g6_dev *dev; static const char *base, *shell_dir, *p0_file; static FILE *cw, *cr;
static int full(int fd, void *p, size_t n, int wr) { char *c = p; while (n) { ssize_t r = wr ? write(fd, c, n) : read(fd, c, n); if (r < 0 && errno == EINTR) continue; if (r <= 0) return -1; c += r; n -= (size_t)r; } return 0; }
__attribute__((format(printf, 2, 3))) static int bad(g6_rep *r, const char *f, ...) { va_list a; va_start(a, f); vsnprintf(r->msg, sizeof r->msg, f, a); va_end(a); r->code = 1; fprintf(stderr, "[worker] %s\n", r->msg); return -1; }
static int reader(const char *cmd) { int a[2], b[2]; if (pipe(a) || pipe(b)) return -1; if (!fork()) { dup2(a[0], 0); dup2(b[1], 1); close(a[1]); close(b[0]); execl("/system/bin/sh", "sh", cmd, (char *)NULL); _exit(127); } close(a[0]); close(b[1]); cw = fdopen(a[1], "w"); cr = fdopen(b[0], "r"); return 0; }
static uint64_t fnv(const unsigned char *p, size_t n) { uint64_t h = 1469598103934665603ull; while (n--) h = (h ^ *p++) * 1099511628211ull; return h; }
static size_t numbers(const g6_io *x) { size_t n = 1; for (int i = 0; i < x->rank; ++i) n *= (size_t)x->dims[i]; return n; }
static void take(float *to, const g6_io *x, const void *from) { const size_t n = numbers(x); if (x->type == 11) { memcpy(to, from, x->bytes); return; }   // whole numbers (PJRT_Buffer_Type 1 to 9) become floats on the way in
#define T(k, t) case k: for (size_t i = 0; i < n; ++i) to[i] = (float)((const t *)from)[i]; break;
  switch (x->type) { T(1, uint8_t) T(2, int8_t) T(3, int16_t) T(4, int32_t) T(5, int64_t) T(6, uint8_t) T(7, uint16_t) T(8, uint32_t) T(9, uint64_t) } }
// Packed weights on disk (G6_PJRT_CACHE, run.sh sets it): STEPS-WEIGHTS.packed, hashes of g.json and w.bin. The next start reads them instead of packing again. At most G6_PJRT_CACHE_MB (4096), the longest unused go first.
static uint64_t hash_of(const void *p, size_t n) { const unsigned char *b = p; uint64_t h[4] = { 1, 2, 3, 4 }, w[4]; const uint64_t K = 0x9E3779B97F4A7C15ull; for (; n >= 32; b += 32, n -= 32) { memcpy(w, b, 32); for (int i = 0; i < 4; ++i) { h[i] = (h[i] ^ w[i]) * K; h[i] ^= h[i] >> 32; } }
  uint64_t r = fnv(b, n) ^ n; for (int i = 0; i < 4; ++i) { r = (r ^ h[i]) * K; r ^= r >> 29; } return r; }
static const char *cache_file(const prog *g, char *f, size_t n) { const char *c = getenv("G6_PJRT_CACHE"); if (!c || !*c) return NULL; snprintf(f, n, "%s/%016llx-%016llx.packed", c, (unsigned long long)g->steps, (unsigned long long)g->key); return f; }
static void make_room(size_t want) { const char *c = getenv("G6_PJRT_CACHE"), *e = getenv("G6_PJRT_CACHE_MB"); const unsigned long long cap = (e && atoll(e) > 0 ? strtoull(e, NULL, 10) : 4096) << 20; for (;;) { DIR *d = opendir(c); if (!d) return; unsigned long long sum = want; time_t oldest = 0; char gone[900] = "";
    for (struct dirent *x; (x = readdir(d));) { const size_t n = strlen(x->d_name); char f[900]; struct stat t; if (n != 40 || strcmp(x->d_name + 33, ".packed")) continue; snprintf(f, sizeof f, "%s/%s", c, x->d_name); if (stat(f, &t)) continue; sum += (unsigned long long)t.st_size; if (!gone[0] || t.st_mtime < oldest) { oldest = t.st_mtime; snprintf(gone, sizeof gone, "%s", f); } } closedir(d); if (sum <= cap || !gone[0] || unlink(gone)) return; } }
static void keep(prog *g) { char f[900]; g->saved = 1; if (!cache_file(g, f, sizeof f)) return; make_room(g->wbytes / 4); const double t = g6_now_ms(); if (!g6_graph_save(g->jit)) fprintf(stderr, "[worker] packed weights kept on disk, %.0f ms\n", g6_now_ms() - t); }
// Writes the NPU's program and packs the matrices. With weights among the inputs this happens when they arrive, not while compiling. They lie in w.bin already: it is the shared file.
static int build(prog *g, g6_rep *r) {
  const double t = g6_now_ms(); const uint64_t key = hash_of(g->map, g->wbytes); if (g->jit && key == g->key) return 0; g->key = key; g->runs = g->saved = 0; if (g->jit) { g6_graph_close(g->jit); g->jit = NULL; } char f[900]; const char *c = cache_file(g, f, sizeof f);
  if (!(g->jit = g6_graph_open_from(dev, shell_dir, p0_file, g->dir, 0, c ? c : "", key))) return bad(r, "our JIT: %s", g6_graph_error()); size_t z; for (int i = 0; i < g->m.nin; ++i) if (g->place[i] >= 0 && (!g6_graph_input(g->jit, g->place[i], &z) || z != numbers(&g->m.in[i]))) return bad(r, "our JIT: input %d has another size", i);
  for (int i = 0; i < g->m.nout; ++i) if (!g6_graph_result(g->jit, i, &z) || z * 4 != g->m.out[i].bytes) return bad(r, "our JIT: result %d has another size", i); int st, np, ti, co; size_t ob; g6_graph_info(g->jit, &st, &np, &ti, &co, &ob); const int disk = g6_graph_from_file(g->jit); if (disk) { utimensat(AT_FDCWD, f, NULL, 0); g->saved = 1; }
  fprintf(stderr, "[worker] NPU program written, %s: %.0f ms, %d steps, %d on the NPU, %d tiles, %d copies\n", disk ? "packed weights from disk" : ti ? "weights packed" : "no matrices", g6_now_ms() - t, st, np, ti, co); if (!ti) g->saved = 1; ++g->builds; if (g->weights && !disk && g->builds == 4) fprintf(stderr, "[worker] the weights changed with every call so far: packing them takes longer than the calculation\n"); return 0; }
static int compile(const char *code, size_t n, g6_rep *r) {
  if (nprog == 256) return bad(r, "256 programs are loaded already"); prog *g = &P[nprog]; memset(g, 0, sizeof *g); char *d = g->dir, f[600], l[1700]; snprintf(d, sizeof g->dir, "%s/p%d", base, nprog); mkdir(d, 0777); snprintf(f, sizeof f, "%s/prog.mlirbc", d);
  FILE *o = fopen(f, "wb"); if (!o || fwrite(code, 1, n, o) != n) return bad(r, "cannot write %s", f); fclose(o); double t0 = g6_now_ms(); fprintf(cw, "%s\n", d); fflush(cw);
  do { if (!fgets(l, sizeof l, cr)) return bad(r, "the reader stopped"); } while (strncmp(l, "G6 ", 3)); l[strcspn(l, "\n")] = 0; if (strncmp(l, "G6 ok", 5)) return bad(r, "reader: %s", l + 3); double t1 = g6_now_ms();
  { char e[900]; snprintf(f, sizeof f, "%s/prog.txt", d); if (shlo2g(f, d, e, sizeof e)) return bad(r, "our JIT: %s", e); }
  snprintf(f, sizeof f, "%s/g.json", d); FILE *gj = fopen(f, "r"); if (!gj) return bad(r, "no step list"); fseek(gj, 0, SEEK_END); const long gn = ftell(gj); rewind(gj); char *gt = malloc((size_t)gn + 1); if (!gt || fread(gt, 1, (size_t)gn, gj) != (size_t)gn) { free(gt); fclose(gj); return bad(r, "no step list"); } fclose(gj); g->steps = hash_of(gt, (size_t)gn); free(gt);
  struct stat ws; snprintf(f, sizeof f, "%s/w.bin", d); if (stat(f, &ws)) return bad(r, "no w.bin"); g->wbytes = (size_t)ws.st_size;
  snprintf(f, sizeof f, "%s/io", d); FILE *q = fopen(f, "r"); if (!q) return bad(r, "no io list"); char k; int ty, rk, used = 0; long long by, at; g->m.shm_size = (g->wbytes + 4095) & ~4095ull;
  while (fscanf(q, " %c %d %lld %lld %d", &k, &ty, &by, &at, &rk) == 5) { const int out = k == 'o'; int *c = out ? &g->m.nout : &g->m.nin; if (*c >= G6_MAXIO || rk > G6_MAXRANK) { fclose(q); return bad(r, "too many inputs, outputs or dimensions"); } g6_io *x = out ? &g->m.out[*c] : &g->m.in[*c]; if (!out) { g->place[*c] = k == 'i' ? used++ : -1; g->at[*c] = at; x->weight = k == 'w'; g->weights += k == 'w'; } ++*c;
    x->type = ty; x->rank = rk; x->bytes = (uint64_t)by; if (!out && x->weight) x->off = (uint64_t)at * 4; else { x->off = g->m.shm_size; g->m.shm_size += ((uint64_t)by + 4095) & ~4095ull; } for (int i = 0; i < rk; ++i) { long long v; if (fscanf(q, "%lld", &v) != 1) v = 0; x->dims[i] = v; } } fclose(q);
  snprintf(g->m.shm, sizeof g->m.shm, "%.240s/w.bin", d); int fd = open(g->m.shm, O_RDWR); if (fd < 0 || fchmod(fd, 0666) || ftruncate(fd, (off_t)g->m.shm_size)) return bad(r, "shared file: %s", strerror(errno)); g->map = mmap(NULL, g->m.shm_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0); close(fd); if (g->map == MAP_FAILED) return bad(r, "shared file: %s", strerror(errno));
  fprintf(stderr, "[worker] program %d: read %.0f ms, translated %.0f ms, %d inputs, %d of them weights, %d results\n", nprog, t1 - t0, g6_now_ms() - t1, g->m.nin, g->weights, g->m.nout); if (!g->weights && build(g, r)) return -1;
  g->m.hash = fnv((const unsigned char *)code, n); r->id = nprog++; r->ms = g6_now_ms() - t0; return 0; }
static int run(int id, int fresh, g6_rep *r) { if (id < 0 || id >= nprog) return bad(r, "no program %d", id); prog *g = &P[id];
  if (g->weights && (fresh || !g->jit) && build(g, r)) return -1; size_t z; for (int i = 0; i < g->m.nin; ++i) if (g->place[i] >= 0) take(g6_graph_input(g->jit, g->place[i], &z), &g->m.in[i], g->map + g->m.in[i].off); const double s = g6_now_ms(); if (g6_graph_run(g->jit)) return bad(r, "our JIT: the NPU stopped the program: %s", g6_graph_error()); r->ms = g6_now_ms() - s; if (!g->saved && (g->builds == 1 || ++g->runs == 2)) keep(g);   // the first weights at once, later ones when they are used a second time: training must not fill the disk
  for (int i = 0; i < g->m.nout; ++i) memcpy(g->map + g->m.out[i].off, g6_graph_result(g->jit, i, &z), g->m.out[i].bytes); __sync_synchronize(); static int told; if (told++ < 40) fprintf(stderr, "[worker] run of program %d: %.3f ms\n", id, r->ms); return 0; }
int main(int c, char **v) { shell_dir = getenv("G6_GRAPH_SHELL"); p0_file = getenv("G6_GRAPH_P0"); if (c < 4 || !shell_dir || !p0_file) { fprintf(stderr, "usage: G6_GRAPH_SHELL=kernels/exprot_m16 G6_GRAPH_P0=p0.bin g6_worker RUNDIR SOCKET READER.sh [connections]\n"); return 2; } setenv("G6_GRAPH_BITS", "8", 0); base = v[1]; int left = c > 4 ? atoi(v[4]) : -1; signal(SIGPIPE, SIG_IGN); umask(0);
  if (reader(v[3])) return 3; if (!(dev = g6_open(6))) { fprintf(stderr, "[worker] NPU: %s\n", g6_last_error ? g6_last_error() : "does not open"); return 4; } struct sockaddr_un u = { .sun_family = AF_UNIX }; if (strlen(v[2]) >= sizeof u.sun_path) { fprintf(stderr, "[worker] the socket's path is too long (%zu characters, at most %zu): use a shorter OUT_DIR\n", strlen(v[2]), sizeof u.sun_path - 1); return 5; } snprintf(u.sun_path, sizeof u.sun_path, "%s", v[2]); unlink(v[2]); int s = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0); if (bind(s, (struct sockaddr *)&u, sizeof u) || listen(s, 4)) { perror("socket"); return 5; } chmod(v[2], 0666); fprintf(stderr, "[worker] ready\n");
  while (left--) { int k = accept4(s, NULL, NULL, SOCK_CLOEXEC); if (k < 0) break; g6_req q; while (!full(k, &q, sizeof q, 0) && q.magic == G6_MAGIC) { g6_rep r; memset(&r, 0, sizeof r); if (q.op == G6_COMPILE) { if (q.bytes > 1ull << 31) break; char *b = malloc(q.bytes + 1); if (full(k, b, q.bytes, 0)) { free(b); break; } compile(b, q.bytes, &r); free(b); if (full(k, &r, sizeof r, 1) || (!r.code && full(k, &P[r.id].m, sizeof(g6_meta), 1))) break; } else { if (q.op == G6_RUN) run((int)q.id, q.bytes & 1, &r); else bad(&r, "unknown request %d", q.op); if (full(k, &r, sizeof r, 1)) break; } } close(k); }
  unlink(v[2]); fclose(cw); return 0; }
