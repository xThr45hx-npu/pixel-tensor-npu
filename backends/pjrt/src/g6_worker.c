// g6_worker.c: the NPU's side of the PJRT plug-in. Takes StableHLO programs over a socket, writes the NPU's instructions for them with our own JIT
// (shlo2g.c -> backends/pytorch/g6_graph.c -> kernels/jit), keeps them loaded and runs them on the G6 through libnpu_g6. No compiler of Google's, and no
// calculation on the CPU: a step that is not built is an error with its name.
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
typedef struct { g6_meta m; g6_graph *jit; char *map; } prog;
static prog P[256]; static int nprog; static g6_dev *dev; static const char *base, *shell_dir, *p0_file; static FILE *cw, *cr;
static int full(int fd, void *p, size_t n, int wr) { char *c = p; while (n) { ssize_t r = wr ? write(fd, c, n) : read(fd, c, n); if (r < 0 && errno == EINTR) continue; if (r <= 0) return -1; c += r; n -= (size_t)r; } return 0; }
__attribute__((format(printf, 2, 3))) static int bad(g6_rep *r, const char *f, ...) { va_list a; va_start(a, f); vsnprintf(r->msg, sizeof r->msg, f, a); va_end(a); r->code = 1; fprintf(stderr, "[worker] %s\n", r->msg); return -1; }
static int reader(const char *cmd) { int a[2], b[2]; if (pipe(a) || pipe(b)) return -1; if (!fork()) { dup2(a[0], 0); dup2(b[1], 1); close(a[1]); close(b[0]); execl("/system/bin/sh", "sh", cmd, (char *)NULL); _exit(127); } close(a[0]); close(b[1]); cw = fdopen(a[1], "w"); cr = fdopen(b[0], "r"); return 0; }
static uint64_t fnv(const unsigned char *p, size_t n) { uint64_t h = 1469598103934665603ull; while (n--) h = (h ^ *p++) * 1099511628211ull; return h; }
static int compile(const char *code, size_t n, g6_rep *r) {
  if (nprog == 256) return bad(r, "256 programs are loaded already"); prog *g = &P[nprog]; memset(g, 0, sizeof *g); char d[512], f[600], l[1700]; snprintf(d, sizeof d, "%s/p%d", base, nprog); mkdir(d, 0777); snprintf(f, sizeof f, "%s/prog.mlirbc", d);
  FILE *o = fopen(f, "wb"); if (!o || fwrite(code, 1, n, o) != n) return bad(r, "cannot write %s", f); fclose(o); double t0 = g6_now_ms(); fprintf(cw, "%s\n", d); fflush(cw);
  do { if (!fgets(l, sizeof l, cr)) return bad(r, "the reader stopped"); } while (strncmp(l, "G6 ", 3)); l[strcspn(l, "\n")] = 0; if (strncmp(l, "G6 ok", 5)) return bad(r, "reader: %s", l + 3); double t1 = g6_now_ms();
  { char e[900]; snprintf(f, sizeof f, "%s/prog.txt", d); if (shlo2g(f, d, e, sizeof e)) return bad(r, "our JIT: %s", e); }
  snprintf(f, sizeof f, "%s/io", d); FILE *q = fopen(f, "r"); if (!q) return bad(r, "no io list"); char k; int ty, rk; long long by; g->m.shm_size = 0;
  while (fscanf(q, " %c %d %lld %d", &k, &ty, &by, &rk) == 4) { int *c = k == 'i' ? &g->m.nin : &g->m.nout; if (*c >= G6_MAXIO || rk > G6_MAXRANK) { fclose(q); return bad(r, "too many inputs, outputs or dimensions"); } g6_io *x = k == 'i' ? &g->m.in[*c] : &g->m.out[*c]; ++*c; x->type = ty; x->rank = rk; x->bytes = (uint64_t)by; x->off = g->m.shm_size; g->m.shm_size += ((uint64_t)by + 4095) & ~4095ull; for (int i = 0; i < rk; ++i) { long long v; if (fscanf(q, "%lld", &v) != 1) v = 0; x->dims[i] = v; } } fclose(q);
  if (!(g->jit = g6_graph_open(dev, shell_dir, p0_file, d, 0))) return bad(r, "our JIT: %s", g6_graph_error()); int st, np, ti, co; size_t ob, z; g6_graph_info(g->jit, &st, &np, &ti, &co, &ob); for (int i = 0; i < g->m.nin; ++i) if (!g6_graph_input(g->jit, i, &z) || z * 4 != g->m.in[i].bytes) return bad(r, "our JIT: input %d has another size", i);
    snprintf(g->m.shm, sizeof g->m.shm, "%s/shared", d); int fd = open(g->m.shm, O_CREAT | O_TRUNC | O_RDWR, 0666); if (fd < 0 || fchmod(fd, 0666) || ftruncate(fd, (off_t)g->m.shm_size)) return bad(r, "shared file: %s", strerror(errno)); g->map = mmap(NULL, g->m.shm_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0); close(fd); if (g->map == MAP_FAILED) return bad(r, "shared file: %s", strerror(errno));
    g->m.hash = fnv((const unsigned char *)code, n); r->id = nprog++; r->ms = g6_now_ms() - t0; fprintf(stderr, "[worker] program %d ready, OWN JIT: read %.0f ms, build + load %.0f ms, %d steps, %d on the NPU, %d tiles, %d copies\n", r->id, t1 - t0, g6_now_ms() - t1, st, np, ti, co); return 0; }
static int run(int id, g6_rep *r) { if (id < 0 || id >= nprog) return bad(r, "no program %d", id); prog *g = &P[id];
  size_t z; for (int i = 0; i < g->m.nin; ++i) memcpy(g6_graph_input(g->jit, i, &z), g->map + g->m.in[i].off, g->m.in[i].bytes); const double s = g6_now_ms(); if (g6_graph_run(g->jit)) return bad(r, "our JIT: the NPU stopped the program: %s", g6_graph_error()); r->ms = g6_now_ms() - s; memcpy(g->map + g->m.out[0].off, g6_graph_output(g->jit, &z), g->m.out[0].bytes); __sync_synchronize(); static int told; if (told++ < 4) fprintf(stderr, "[worker] run of program %d, own JIT: %.3f ms\n", id, r->ms); return 0; }
int main(int c, char **v) { shell_dir = getenv("G6_GRAPH_SHELL"); p0_file = getenv("G6_GRAPH_P0"); if (c < 4 || !shell_dir || !p0_file) { fprintf(stderr, "usage: G6_GRAPH_SHELL=kernels/exprot_m16 G6_GRAPH_P0=p0.bin g6_worker RUNDIR SOCKET READER.sh [connections]\n"); return 2; } base = v[1]; int left = c > 4 ? atoi(v[4]) : -1; signal(SIGPIPE, SIG_IGN); umask(0);
  if (reader(v[3])) return 3; if (!(dev = g6_open(6))) { fprintf(stderr, "[worker] NPU: %s\n", g6_last_error ? g6_last_error() : "does not open"); return 4; } struct sockaddr_un u = { .sun_family = AF_UNIX }; if (strlen(v[2]) >= sizeof u.sun_path) { fprintf(stderr, "[worker] the socket's path is too long (%zu characters, at most %zu): use a shorter OUT_DIR\n", strlen(v[2]), sizeof u.sun_path - 1); return 5; } snprintf(u.sun_path, sizeof u.sun_path, "%s", v[2]); unlink(v[2]); int s = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0); if (bind(s, (struct sockaddr *)&u, sizeof u) || listen(s, 4)) { perror("socket"); return 5; } chmod(v[2], 0666); fprintf(stderr, "[worker] ready\n");
  while (left--) { int k = accept4(s, NULL, NULL, SOCK_CLOEXEC); if (k < 0) break; g6_req q; while (!full(k, &q, sizeof q, 0) && q.magic == G6_MAGIC) { g6_rep r; memset(&r, 0, sizeof r); if (q.op == G6_COMPILE) { if (q.bytes > 1ull << 31) break; char *b = malloc(q.bytes + 1); if (full(k, b, q.bytes, 0)) { free(b); break; } compile(b, q.bytes, &r); free(b); if (full(k, &r, sizeof r, 1) || (!r.code && full(k, &P[r.id].m, sizeof(g6_meta), 1))) break; } else { if (q.op == G6_RUN) run((int)q.id, &r); else bad(&r, "unknown request %d", q.op); if (full(k, &r, sizeof r, 1)) break; } } close(k); }
  unlink(v[2]); fclose(cw); return 0; }
