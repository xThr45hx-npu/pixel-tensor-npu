// npu_g6.c — see npu_g6.h. Two transports: direct (DarwinnApi2 in /vendor/lib64/libedgetpu_util.so; symbol/ABI usage follows
// santafe/dar_run.c, verified on G6 2026-10-30) and Tachyon (npu_g6_tachyon.inc: the Tachyon compute service, no root).
#define _GNU_SOURCE
#include "npu_g6.h"
#include <dlfcn.h>
#include <fcntl.h>
#include <linux/dma-heap.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#include <sys/file.h>
#include <sys/stat.h>

typedef struct { uint64_t code; const char *msg; } St;
static St (*GetDefaultDeviceSpec)(int *, uint8_t *, int *, int *, const char **, int *);
static St (*CreateVirtualDevice)(int, uint8_t, int, int, const char *, int, void **);
static void *(*EdgeTpuDevice_GetVirtualDevice)(void *);
static void *(*VirtualDevice_GetBufferFactory)(void *);
static St (*VirtualDevice_RegisterGraphWithExternalParameter)(void *, const void *, size_t, int, int, int, int, void **, size_t, void **);
static St (*VirtualDevice_RegisterGraph)(void *, const void *, size_t, int, int, int, int, void **);   // monolithic DGC0 (optional symbol)
// (vdev, image, size, 0, 0, 1, 0, ext params, n_ext, large buffers, n_large, client intermediate (scratch) buffer, &graph): layout
// from the vendor wrappers, which all call one internal registration function (optional symbol)
static St (*VirtualDevice_RegisterGraphWithIntermediateBuffers)(void *, const void *, size_t, int, int, int, int, void **, size_t, void **, size_t, void *, void **);
static St (*Graph_GetInputTensor)(void *, int, void **), (*Graph_GetOutputTensor)(void *, int, void **);
static size_t (*TensorInfo_SizeBytes)(void *);
static void *(*AllocateMemoryOptions2)(int, int, int, int);
static St (*BufferFactory_ImportBufferByFd)(void *, void *, int, int, size_t, size_t, void **);
static St (*Buffer_MapToDevice)(void *), (*Buffer_FlushCache)(void *), (*Buffer_InvalidateCache)(void *);
static St (*VirtualDevice_CreateInferenceRequest)(void *, void *, void **);
static St (*InferenceRequest_AddInput)(void *, int, void *), (*InferenceRequest_AddOutput)(void *, int, void *);
static St (*InferenceRequest_SetPowerState)(void *, int), (*InferenceRequest_SetMemoryPowerState)(void *, int);
static St (*VirtualDevice_Submit)(void *, void *), (*Request_Wait)(void *);
static int (*Request_IsCompleted)(void *);   // bool in w0 (libedgetpu_util disassembly, 12-10); optional
static void (*Request_Free)(void *);
static St (*Request_GetTiming)(void *, void **); static void (*TimingInfo_Free)(void *);   // optional (g6_wait_timing)
static St (*VirtualDevice_CreateTpuAndMemoryWakeLock)(void *, int, int, void **);
static St (*Graph_SetExternalParameter)(void *, int, void *), (*VirtualDevice_UnregisterGraph)(void *, void *);
static void (*Buffer_Free)(void *);
static St (*VirtualDevice_CreateAcquireWakeLockRequest)(void *, void *, void **), (*VirtualDevice_CreateReleaseWakeLockRequest)(void *, void *, void **);

struct g6_dev { void *vdev, *fac, *mem, *wl; int ps, mps, awake; };
struct tprog;
#define G6_MAXP 32   /* parameter blobs per program (SD1.5 CLIP has 27) */
struct g6_prog { const void *desc; size_t n_desc; void *bp[G6_MAXP]; int np; const char *dir; struct tprog *tp; void *mono; size_t n_mono; int dropped, mono_heap;
  g6_buf *own[G6_MAXP]; };   // own: the buffers behind bp, freed by g6_unload
// bp[1] = per-graph weights; mono = monolithic program (SDK 2.3 plugin route: program.dgc0, DIVE image + weights inline), mmapped read-only

static int bad(St s, const char *what) {
  if (!s.code) return 0;
  fprintf(stderr, "[g6eng] %s: code %llu %s\n", what, (unsigned long long)s.code, s.msg ? s.msg : ""); return 1;
}
double g6_now_ms(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
static void *read_file(const char *p, size_t *n) {
  FILE *f = fopen(p, "rb"); if (!f) return NULL;
  fseek(f, 0, SEEK_END); const long l = ftell(f); fseek(f, 0, SEEK_SET); if (l < 0) { fclose(f); return NULL; }
  *n = (size_t)l; void *b = malloc(*n ? *n : 1); if (b && fread(b, 1, *n, f) != *n) { free(b); b = NULL; }
  fclose(f); return b;
}
#include "npu_g6_tachyon.inc"
#define LOAD(n) do { *(void **)&n = dlsym(L, "DarwinnApi2_" #n); if (!n) *(void **)&n = dlsym(L, "DarwinnDelegate_" #n); \
  if (!n) { fprintf(stderr, "[g6eng] missing %s\n", #n); return NULL; } } while (0)

static void npu_lock(void) {                              // cross-agent NPU runtime lock: one process on the NPU at a time
  const char *e = getenv("G6_NOLOCK"); if (e && *e == '1') return;
  const char *lp = getenv("G6_LOCK_PATH");   // default /data/local/tmp/.npu_lock; a ROM service uses its own directory
  int fd = open(lp && *lp ? lp : "/data/local/tmp/.npu_lock", O_RDWR | O_CREAT | O_CLOEXEC, 0666); if (fd < 0) { perror("[g6eng] .npu_lock"); return; }
  fchmod(fd, 0666); double a = g6_now_ms();
  if (flock(fd, LOCK_EX) != 0) { perror("[g6eng] flock"); close(fd); return; }
  double w = g6_now_ms() - a; if (w > 100) fprintf(stderr, "[g6eng] waited %.0f ms for /data/local/tmp/.npu_lock\n", w);
  /* fd intentionally kept open: the lock is held until the process exits */
}
static g6_dev *direct_open(int ps) {
  npu_lock();
  void *L = dlopen("/vendor/lib64/libedgetpu_util.so", RTLD_NOW | RTLD_LOCAL);
  if (!L) { fprintf(stderr, "[g6eng] dlopen: %s\n", dlerror()); return NULL; }
  LOAD(GetDefaultDeviceSpec); LOAD(CreateVirtualDevice); LOAD(EdgeTpuDevice_GetVirtualDevice); LOAD(VirtualDevice_GetBufferFactory);
  LOAD(VirtualDevice_RegisterGraphWithExternalParameter); LOAD(Graph_GetInputTensor); LOAD(Graph_GetOutputTensor);
  LOAD(TensorInfo_SizeBytes); LOAD(AllocateMemoryOptions2); LOAD(BufferFactory_ImportBufferByFd);
  LOAD(Buffer_MapToDevice); LOAD(Buffer_FlushCache); LOAD(Buffer_InvalidateCache);
  LOAD(VirtualDevice_CreateInferenceRequest); LOAD(InferenceRequest_AddInput); LOAD(InferenceRequest_AddOutput);
  LOAD(InferenceRequest_SetPowerState); LOAD(InferenceRequest_SetMemoryPowerState); LOAD(VirtualDevice_Submit); LOAD(Request_Wait); LOAD(Request_Free);
  *(void **)&VirtualDevice_RegisterGraph = dlsym(L, "DarwinnApi2_VirtualDevice_RegisterGraph");
  *(void **)&VirtualDevice_RegisterGraphWithIntermediateBuffers = dlsym(L, "DarwinnApi2_VirtualDevice_RegisterGraphWithIntermediateBuffers");
  *(void **)&Request_IsCompleted = dlsym(L, "DarwinnApi2_Request_IsCompleted");
  *(void **)&Request_GetTiming = dlsym(L, "DarwinnApi2_Request_GetTiming"); *(void **)&TimingInfo_Free = dlsym(L, "DarwinnApi2_Request_TimingInfo_Free");   // optional (G6_SPIN)
  LOAD(VirtualDevice_CreateTpuAndMemoryWakeLock); LOAD(VirtualDevice_CreateAcquireWakeLockRequest); LOAD(VirtualDevice_CreateReleaseWakeLockRequest);
  LOAD(Graph_SetExternalParameter); LOAD(VirtualDevice_UnregisterGraph); LOAD(Buffer_Free);
  int fam = 0, dt = 0, cnt = 0, fl = 0; uint8_t ht = 0; const char *sp = NULL; void *edev = NULL, *wl = NULL, *wr = NULL;
  if (bad(GetDefaultDeviceSpec(&fam, &ht, &dt, &cnt, &sp, &fl), "GetDefaultDeviceSpec")) return NULL;
  if (bad(CreateVirtualDevice(fam, ht, dt, cnt, sp, fl, &edev), "CreateVirtualDevice")) return NULL;
  g6_dev *d = calloc(1, sizeof *d); d->ps = ps;
  const char *e = getenv("G6_MPS"); d->mps = e && *e ? atoi(e) : 6;            // per-request memory power state (default 6 = full; -1: not set)
  e = getenv("G6_WL_MEM"); int wl_mem = e && *e ? atoi(e) : 6;                // wake lock memory argument (default 6; 1 = weights stream at ~11 instead of ~61 GB/s)
  e = getenv("G6_WL_TPU"); int wl_tpu = e && *e ? atoi(e) : 6;                // wake lock TPU argument (default 6)
  d->vdev = EdgeTpuDevice_GetVirtualDevice(edev); d->fac = VirtualDevice_GetBufferFactory(d->vdev);
  if (bad(VirtualDevice_CreateTpuAndMemoryWakeLock(d->vdev, wl_tpu, wl_mem, &wl), "WakeLock")) return NULL;
  if (bad(VirtualDevice_CreateAcquireWakeLockRequest(d->vdev, wl, &wr), "AcquireReq")) return NULL;
  if (bad(VirtualDevice_Submit(d->vdev, wr), "AcquireSubmit") || bad(Request_Wait(wr), "AcquireWait")) return NULL;
  Request_Free(wr); d->wl = wl; d->awake = 1;
  d->mem = AllocateMemoryOptions2(0, 1, 1, 0);
  return d;
}
int g6_transport(g6_dev *d) { (void)d; return tach; }
g6_dev *g6_open(int ps) {
  const char *t = getenv("G6_TRANSPORT");
  if (!(t && !strcmp(t, "tachyon"))) {
    g6_dev *d = direct_open(ps);
    if (d || (t && !strcmp(t, "direct"))) return d;
    fprintf(stderr, "[g6eng] direct NPU access unavailable; using the Tachyon service (no root)\n");
  }
  if (t_open()) return NULL;
  g6_dev *d = calloc(1, sizeof *d); d->ps = ps; d->mps = -1;
  { const char *e = getenv("G6_MPS"); tps = ps; tmps = e && *e ? atoi(e) : 6; }   // -> per-graph power-state annotations (~10 % faster calls)
  fprintf(stderr, "[g6eng] transport: Tachyon\n");
  return d;
}
static g6_buf *alloc_heap(g6_dev *d, size_t size, const char *heap) {
  char hp[128]; const char *hn = getenv("G6_HEAP");                      // optional heap override, default "system"
  snprintf(hp, sizeof hp, "/dev/dma_heap/%s", hn && *hn ? hn : heap);
  int h = open(hp, O_RDONLY | O_CLOEXEC);   // read-only is enough to allocate (as AOSP libdmabufheap); the node is 0444, so no root
  if (h < 0) h = open(hp, O_RDWR | O_CLOEXEC);
  if (h < 0) { perror(hp); return NULL; }
  struct dma_heap_allocation_data a = { .len = (size + 4095) & ~(size_t)4095, .fd_flags = O_RDWR | O_CLOEXEC };
  int r = ioctl(h, DMA_HEAP_IOCTL_ALLOC, &a); close(h); if (r < 0) return NULL;
  g6_buf *b = calloc(1, sizeof *b); b->size = size; b->fd = a.fd;
  b->host = mmap(NULL, a.len, PROT_READ | PROT_WRITE, MAP_SHARED, a.fd, 0); if (b->host == MAP_FAILED) { perror("[g6eng] mmap"); close(a.fd); free(b); return NULL; }
  if (tach) { if (t_reg(b, 0)) { munmap(b->host, a.len); close(a.fd); free(b); return NULL; } return b; }
  if (bad(BufferFactory_ImportBufferByFd(d->fac, d->mem, 0, a.fd, size, 0, &b->dev), "ImportBufferByFd") || bad(Buffer_MapToDevice(b->dev), "MapToDevice")) {
    if (b->dev) Buffer_Free(b->dev); munmap(b->host, a.len); close(a.fd); free(b); return NULL; }
  return b;
}
// ---- G6_GUARD: catch CPU writes into buffers the NPU writes (see npu_g6.h)
#include <signal.h>
static int gmode = -1;                                       // -1 unread, 0 off, 1 strict (mprotect + abort), 2 report only
static struct { char *a; size_t n; size_t size; } greg[4096]; static int ngreg;
static struct sigaction gold;
static void gputs(const char *s) { ssize_t r = write(2, s, strlen(s)); (void)r; }
static void ghex(const char *pre, uint64_t v) {
  char b[40]; int i = 0; b[i++] = '0'; b[i++] = 'x'; for (int k = 60; k >= 0; k -= 4) b[i++] = "0123456789abcdef"[(v >> k) & 15]; b[i] = 0;
  gputs(pre); gputs(b);
}
static void gsegv(int sig, siginfo_t *si, void *uc) {
  char *a = (char *)si->si_addr;
  for (int i = 0; i < ngreg; ++i) if (greg[i].a && a >= greg[i].a && a < greg[i].a + greg[i].n) {
    gputs("[g6eng] G6_GUARD: CPU write into an NPU output buffer"); ghex(" at ", (uint64_t)a); ghex(" (buffer ", (uint64_t)greg[i].a);
    ghex(", size ", greg[i].size); gputs("): its dirty cache lines would land on later NPU results. Write CPU data into a separate "
      "buffer that the NPU only reads.\n"); abort();
  }
  sigaction(SIGSEGV, &gold, NULL); (void)sig; (void)uc;     // not ours: default handling on return (the access faults again)
}
static int guard_mode(void) {
  if (gmode < 0) {
    const char *e = getenv("G6_GUARD"); gmode = e && *e ? atoi(e) : 0;
    if (gmode == 1) { struct sigaction sa; memset(&sa, 0, sizeof sa); sa.sa_sigaction = gsegv; sa.sa_flags = SA_SIGINFO; sigaction(SIGSEGV, &sa, &gold);
      fprintf(stderr, "[g6eng] G6_GUARD=1: NPU output buffers are read-only for the CPU\n"); }
  }
  return gmode;
}
static int g6_clean(g6_buf *b);
static void guard_out(g6_buf *b) {                          // b is about to be an NPU output (first time: clean the CPU cache once,
  if (b->npu_out) return;                                   // so CPU initialization like memset can't land on NPU results later)
  g6_clean(b); b->npu_out = 1;
  if (!guard_mode()) return;
  if (gmode != 1 || tach || !b->host || ((uintptr_t)b->host & 4095)) return;   // strict: page-aligned own mappings only (not views)
  size_t n = (b->size + 4095) & ~(size_t)4095;
  if (mprotect(b->host, n, PROT_READ)) { perror("[g6eng] G6_GUARD mprotect"); return; }
  for (int i = 0; i < ngreg; ++i) if (!greg[i].a) { greg[i].a = b->host; greg[i].n = n; greg[i].size = b->size; return; }
  if (ngreg < 4096) { greg[ngreg].a = b->host; greg[ngreg].n = n; greg[ngreg].size = b->size; ++ngreg; }
}
static void guard_forget(g6_buf *b) { for (int i = 0; i < ngreg; ++i) if (greg[i].a == b->host) greg[i].a = NULL; }
static int guard_flush(g6_buf *b) {                         // a flush means the CPU wrote the buffer
  if (!b->npu_out || !guard_mode()) return 0;
  fprintf(stderr, "[g6eng] G6_GUARD: g6_flush of an NPU output buffer (%p, %zu B): the CPU wrote into a buffer the NPU writes\n", b->host, b->size);
  if (gmode == 1) abort();
  b->npu_out = 0; return 0;                                  // report mode: once per buffer
}
static int dsync(g6_buf *b, uint64_t f) { struct dma_buf_sync s = { f }; return ioctl(b->fd, DMA_BUF_IOCTL_SYNC, &s) ? (perror("[g6eng] DMA_BUF_IOCTL_SYNC"), 1) : 0; }
g6_buf *g6_alloc(g6_dev *d, size_t size) { return alloc_heap(d, size, "system"); }
// Host-write-only buffers (the host never reads them back): with Tachyon from the uncached heap (write-combined host mapping), since
// the service syncs the CPU caches over every attached buffer on every call (~0.1 ms per MB; free for uncached buffers).
g6_buf *g6_alloc_wc(g6_dev *d, size_t size) { return alloc_heap(d, size, tach ? "system-uncached" : "system"); }
static int g6_clean(g6_buf *b) { if (tach) return b->host ? dsync(b, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE) : 0; return bad(Buffer_FlushCache(b->dev), "FlushCache"); }
int g6_flush(g6_buf *b) { guard_flush(b); if (tach) return b->host ? dsync(b, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE) : 0; return bad(Buffer_FlushCache(b->dev), "FlushCache"); }
int g6_invalidate(g6_buf *b) { if (tach) return b->host ? dsync(b, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ) : 0; return bad(Buffer_InvalidateCache(b->dev), "InvalidateCache"); }
static g6_buf *import_file(g6_dev *d, const char *path) {
  FILE *f = fopen(path, "rb"); if (!f) { fprintf(stderr, "[g6eng] missing %s\n", path); return NULL; }   // straight into the dma-buf:
  fseek(f, 0, SEEK_END); size_t n = (size_t)ftell(f); fseek(f, 0, SEEK_SET);                                 // no heap copy (SD UNet p1 = 1.76 GB)
  g6_buf *b = g6_alloc(d, n ? n : 1); if (!b) { fclose(f); return NULL; }
  size_t got = fread(b->host, 1, n, f); fclose(f); if (got != n) { fprintf(stderr, "[g6eng] short read %s\n", path); g6_buf_free(b); return NULL; }
  if (g6_flush(b)) { g6_buf_free(b); return NULL; } return b;
}
static struct gown { void *g; g6_buf *b; struct gown *next; } *gowns;   // weights that g6_bind read from a file for one graph: freed with it
static void gown_add(void *g, g6_buf *b) { struct gown *w = malloc(sizeof *w); if (!w) return; w->g = g; w->b = b; w->next = gowns; gowns = w; }
static void gown_drop(const void *g) { for (struct gown **pp = &gowns; *pp;) { struct gown *w = *pp; if (w->g != g) { pp = &w->next; continue; } *pp = w->next; g6_buf_free(w->b); free(w); } }
g6_prog *g6_load(g6_dev *d, const char *dir) {
  char path[600]; g6_prog *p = calloc(1, sizeof *p); if (!p || !(p->dir = strdup(dir))) { free(p); return NULL; }
  if (tach) { if (!(p->tp = t_prog_load(dir))) { g6_unload(d, p); return NULL; } return p; }
  snprintf(path, sizeof path, "%s/desc.bin", dir);
  if (access(path, R_OK)) {                                  // no desc.bin: monolithic program.dgc0 (SDK 2.3 plugin route)
    snprintf(path, sizeof path, "%s/program.dgc0", dir); struct stat st; int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0 || fstat(fd, &st)) { if (fd >= 0) close(fd); fprintf(stderr, "[g6eng] %s: no desc.bin or program.dgc0\n", dir); g6_unload(d, p); return NULL; }
    p->n_mono = st.st_size;
    if (getenv("G6_MONO_READ")) {                            // read() into memory (large sequential reads) instead of mmap + faults
      p->mono = malloc(p->n_mono); p->mono_heap = 1; size_t got = 0;
      while (p->mono && got < p->n_mono) { ssize_t r = read(fd, (char *)p->mono + got, p->n_mono - got > (8u << 20) ? (8u << 20) : p->n_mono - got); if (r <= 0) break; got += r; }
      if (getenv("G6_DROP_FILE_CACHE")) posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);   // our copy (then the driver's) is enough
      close(fd); if (!p->mono || got != p->n_mono) { fprintf(stderr, "[g6eng] read %s failed\n", path); g6_unload(d, p); return NULL; }
      return p;
    }
    p->mono = mmap(NULL, p->n_mono, PROT_READ, MAP_PRIVATE, fd, 0); close(fd);
    if (p->mono == MAP_FAILED) { perror("[g6eng] mmap program.dgc0"); p->mono = NULL; g6_unload(d, p); return NULL; }
    return p;
  }
  p->desc = read_file(path, &p->n_desc); if (!p->desc) { g6_unload(d, p); return NULL; }
  p->np = 0;                                               // params = 1 + highest pK.bin present (p1 = weights may be absent: template dirs)
  for (int k = 0; k < G6_MAXP; ++k) { snprintf(path, sizeof path, "%s/p%d.bin", dir, k); if (!access(path, R_OK)) p->np = k + 1; }
  if (p->np < 2) p->np = 2;
  for (int k = 0; k < p->np; ++k) if (k != 1) { snprintf(path, sizeof path, "%s/p%d.bin", dir, k); if (!(p->own[k] = import_file(d, path))) { g6_unload(d, p); return NULL; } p->bp[k] = p->own[k]->dev; }
  return p;
}
void *g6_bind(g6_dev *d, g6_prog *p, const char *p1) {
  if (p->dropped) { fprintf(stderr, "[g6eng] bind after g6_drop_image\n"); return NULL; }
  char path[600]; if (!p1) { snprintf(path, sizeof path, "%s/p1.bin", p->dir); p1 = path; }
  if (tach) {                                                   // own weights: a container of its own, loaded now
    struct tcont *c = calloc(1, sizeof *c); if (!(c->own = read_file(p1, &c->ownlen))) { fprintf(stderr, "[g6eng] missing %s\n", p1); free(c); return NULL; }
    c->next = tconts; tconts = c; struct tgraph *g = t_add(c, p->tp); if (t_load(c)) { t_unbind(g); return NULL; } return g;
  }
  if (p->mono) {
    void *g = NULL;
    if (!VirtualDevice_RegisterGraph) { fprintf(stderr, "[g6eng] no DarwinnApi2_VirtualDevice_RegisterGraph for a monolithic program\n"); return NULL; }
    if (bad(VirtualDevice_RegisterGraph(d->vdev, p->mono, p->n_mono, 0, 0, 1, 0, &g), "RegisterGraph(monolithic)")) return NULL;
    return g;
  }
  void *bp[G6_MAXP], *g = NULL; memcpy(bp, p->bp, sizeof bp); g6_buf *w = import_file(d, p1); if (!w) return NULL; bp[1] = w->dev;
  if (bad(VirtualDevice_RegisterGraphWithExternalParameter(d->vdev, p->desc, p->n_desc, 0, 0, 1, 0, bp, p->np, &g), "RegisterGraph")) { g6_buf_free(w); return NULL; }
  gown_add(g, w); return g;
}
void *g6_bind_scratch(g6_dev *d, g6_prog *p, g6_buf *scratch) {   // register with a caller-owned intermediate (scratch) buffer
  if (p->dropped) { fprintf(stderr, "[g6eng] bind after g6_drop_image\n"); return NULL; }
  if (tach) { fprintf(stderr, "[g6eng] g6_bind_scratch: not with Tachyon\n"); return NULL; }
  if (!VirtualDevice_RegisterGraphWithIntermediateBuffers) { fprintf(stderr, "[g6eng] no RegisterGraphWithIntermediateBuffers\n"); return NULL; }
  void *g = NULL;
  if (p->mono) {
    if (bad(VirtualDevice_RegisterGraphWithIntermediateBuffers(d->vdev, p->mono, p->n_mono, 0, 0, 1, 0, NULL, 0, NULL, 0, scratch->dev, &g),
            "RegisterGraphWithIntermediateBuffers(monolithic)")) return NULL;
    return g;
  }
  char path[600]; snprintf(path, sizeof path, "%s/p1.bin", p->dir);
  void *bp[G6_MAXP]; memcpy(bp, p->bp, sizeof bp); g6_buf *w = import_file(d, path); if (!w) return NULL; bp[1] = w->dev;
  if (bad(VirtualDevice_RegisterGraphWithIntermediateBuffers(d->vdev, p->desc, p->n_desc, 0, 0, 1, 0, bp, p->np, NULL, 0, scratch->dev, &g),
          "RegisterGraphWithIntermediateBuffers")) { g6_buf_free(w); return NULL; }
  gown_add(g, w); return g;
}
void *g6_bind_buf(g6_dev *d, g6_prog *p, g6_buf *p1) {
  if (tach) { if (!p1->host) { fprintf(stderr, "[g6eng] tachyon: bind to a released buffer\n"); return NULL; } return t_bind_buf(p->tp, p1); }
  void *bp[G6_MAXP], *g = NULL; memcpy(bp, p->bp, sizeof bp); bp[1] = p1->dev;
  if (bad(VirtualDevice_RegisterGraphWithExternalParameter(d->vdev, p->desc, p->n_desc, 0, 0, 1, 0, bp, p->np, &g), "RegisterGraph")) return NULL;
  return g;
}
size_t g6_in_size(void *g, int i) { if (tach) { struct tprog *p = ((struct tgraph *)g)->p; return i >= 0 && i < p->nin ? p->in[i].bytes : 0; } void *t = NULL; return bad(Graph_GetInputTensor(g, i, &t), "GetInputTensor") ? 0 : TensorInfo_SizeBytes(t); }
size_t g6_out_size(void *g, int i) { if (tach) { struct tprog *p = ((struct tgraph *)g)->p; return i >= 0 && i < p->nout ? p->out[i].bytes : 0; } void *t = NULL; return bad(Graph_GetOutputTensor(g, i, &t), "GetOutputTensor") ? 0 : TensorInfo_SizeBytes(t); }
int g6_num_outputs(void *g) { if (tach) return ((struct tgraph *)g)->p->nout; int n = 0; void *t = NULL; while (n < 64 && !Graph_GetOutputTensor(g, n, &t).code) ++n; return n; }
// A request is single-use (resubmitting a completed one fails: "ValidateState failed. current state_: 3, expected state: 0"),
// so g6_prepare builds the next one ahead (e.g. while the NPU runs the current call: ~60-85 us of host work off the critical path)
// and g6_start submits it. g6_submit = both.
void *g6_prepare(g6_dev *d, void *g, g6_buf **in, int nin, g6_buf **out, int nout) {
  for (int i = 0; i < nout; ++i) guard_out(out[i]);
  if (tach) return t_prepare(g, in, nin, out, nout);
  void *r = NULL;
  if (bad(VirtualDevice_CreateInferenceRequest(d->vdev, g, &r), "CreateInferenceRequest")) return NULL;
  if ((d->ps >= 0 && bad(InferenceRequest_SetPowerState(r, d->ps), "SetPowerState")) ||
      (d->mps >= 0 && bad(InferenceRequest_SetMemoryPowerState(r, d->mps), "SetMemoryPowerState"))) { Request_Free(r); return NULL; }
  for (int i = 0; i < nin; ++i) if (bad(InferenceRequest_AddInput(r, i, in[i]->dev), "AddInput")) { Request_Free(r); return NULL; }
  for (int i = 0; i < nout; ++i) if (bad(InferenceRequest_AddOutput(r, i, out[i]->dev), "AddOutput")) { Request_Free(r); return NULL; }
  return r;
}
int g6_start(g6_dev *d, void *r) {
  if (tach) { struct tlane *l = r; if (t_start(l)) { l->busy = 0; return 1; } return 0; }
  return bad(VirtualDevice_Submit(d->vdev, r), "Submit");
}
void g6_discard(void *r) { if (!r) return; if (tach) { ((struct tlane *)r)->busy = 0; return; } Request_Free(r); }
void *g6_submit(g6_dev *d, void *g, g6_buf **in, int nin, g6_buf **out, int nout) {
  if (tach && crec) { for (int i = 0; i < nout; ++i) guard_out(out[i]); return t_record(g, in, nin, out, nout); }
  void *r = g6_prepare(d, g, in, nin, out, nout); if (!r) return NULL;
  if (g6_start(d, r)) { g6_discard(r); return NULL; }
  return r;
}
int g6_chain_begin(g6_dev *d) { (void)d; static int off = -1; if (off < 0) { const char *e = getenv("G6_CHAIN"); off = e && *e == '0'; } if (!tach || off || crec) return 0; crec = 1; cn = cnp = cover = 0; return 1; }
int g6_chain_end(g6_dev *d) { (void)d; return tach && crec ? t_chain_end() : 0; }
// G6_SPIN=1: poll Request_IsCompleted before the blocking wait (skips the sleeping thread's wake-up; keeps one core busy)
int g6_wait(void *r) {
  if (tach) { struct tlane *l = r; int e = t_finish(l); l->busy = 0; return e; }
  static int spin = -1; if (spin < 0) { const char *e = getenv("G6_SPIN"); spin = e && *e == '1' && Request_IsCompleted; }
  if (spin) while (!(Request_IsCompleted(r) & 1)) { __asm__ volatile("yield"); }
  int e = bad(Request_Wait(r), "Wait"); Request_Free(r); return e;
}
// g6_wait + the vendor's TimingInfo (int64 fields: created, timeout_start, enqueued, submitted, completed, tpu_work ns, total fw ns):
// t[0] = submitted -> completed, t[1] = firmware total, t[2] = TPU work, ms; all -1 when the library has no GetTiming
int g6_wait_timing(void *r, double t[3]) {
  t[0] = t[1] = t[2] = -1;
  if (tach) return g6_wait(r);
  int e = bad(Request_Wait(r), "Wait");
  void *ti = NULL;
  if (!e && Request_GetTiming && !Request_GetTiming(r, &ti).code && ti) {
    const int64_t *f = (const int64_t *)ti; t[0] = (f[4] - f[3]) / 1e6; t[1] = f[6] / 1e6; t[2] = f[5] / 1e6;
    if (TimingInfo_Free) TimingInfo_Free(ti);
  }
  Request_Free(r); return e;
}
g6_buf *g6_import_fd(g6_dev *d, int fd, size_t size, int map_host) {
  g6_buf *b = calloc(1, sizeof *b); b->size = size; b->fd = fd; b->host = NULL;
  if (map_host && (b->host = mmap(NULL, (size + 4095) & ~(size_t)4095, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0)) == MAP_FAILED) { free(b); return NULL; }
  if (tach ? t_reg(b, 0) : bad(BufferFactory_ImportBufferByFd(d->fac, d->mem, 0, fd, size, 0, &b->dev), "ImportBufferByFd") || bad(Buffer_MapToDevice(b->dev), "MapToDevice")) {   // fd stays the caller's
    if (!tach && b->dev) Buffer_Free(b->dev); if (b->host) munmap(b->host, (size + 4095) & ~(size_t)4095); free(b); return NULL; }
  return b;
}
g6_buf *g6_view(g6_dev *d, g6_buf *b, size_t off, size_t size) {   // [off, off+size) of b as its own device buffer (same memory)
  const size_t have = (b->size + 4095) & ~(size_t)4095;                 // what is mapped
  if (off > have || size > have - off) { fprintf(stderr, "[g6eng] view [%zu, +%zu) is outside its buffer of %zu bytes\n", off, size, b->size); return NULL; }
  int fd = dup(b->fd); if (fd < 0) return NULL;
  g6_buf *v = calloc(1, sizeof *v); v->size = size; v->fd = fd; v->host = b->host ? (char *)b->host + off : NULL;
  if (tach) { if (t_reg(v, off)) { close(fd); free(v); return NULL; } return v; }
  if (bad(BufferFactory_ImportBufferByFd(d->fac, d->mem, 0, fd, size, off, &v->dev), "ImportBufferByFd(view)")) { close(fd); free(v); return NULL; }
  if (bad(Buffer_MapToDevice(v->dev), "MapToDevice(view)")) { Buffer_Free(v->dev); close(fd); free(v); return NULL; }
  return v;
}
void g6_view_free(g6_buf *v) { if (tach) t_unreg(v); else Buffer_Free(v->dev); close(v->fd); free(v); }   // the parent keeps the host mapping
void g6_buf_free(g6_buf *b) {
  if (tach) {
    for (struct tcont *c = tconts; c; c = c->next) if (c->p1 == b) { if (!c->loaded) t_load(c); c->p1 = NULL; }
    t_unreg(b); if (b->host) { munmap(b->host, (b->size + 4095) & ~(size_t)4095); close(b->fd); } free(b); return;
  }
  guard_forget(b);
  Buffer_Free(b->dev); if (b->host) munmap(b->host, (b->size + 4095) & ~(size_t)4095); close(b->fd); free(b);
}
int g6_set_param(void *g, int idx, g6_buf *b) { if (tach) return t_set_param(g, idx, b); return bad(Graph_SetExternalParameter(g, idx, b->dev), "SetExternalParameter"); }
int g6_unbind(g6_dev *d, void *g) { if (tach) return t_unbind(g); if (bad(VirtualDevice_UnregisterGraph(d->vdev, g), "UnregisterGraph")) return 1; gown_drop(g); return 0; }
void g6_drop_image(g6_prog *p) {                          // monolithic: the driver copied the image at bind; drop our mapping
  if (p && p->mono) { if (p->mono_heap) free(p->mono); else munmap(p->mono, p->n_mono); p->mono = NULL; p->n_mono = 0; p->dropped = 1; }
}
void g6_unload(g6_dev *d, g6_prog *p) {                  // after g6_unbind of every graph bound to p
  (void)d; if (!p) return;
  if (p->mono) { if (p->mono_heap) free(p->mono); else munmap(p->mono, p->n_mono); }
  for (int k = 0; k < G6_MAXP; ++k) if (p->own[k]) g6_buf_free(p->own[k]);
  t_prog_free(p->tp); free((void *)p->desc); free((void *)p->dir); free(p);
}
int g6_wake(g6_dev *d, int on) {                         // acquire (1) / release (0) the device wake lock created by g6_open
  if (tach || !!on == d->awake) return 0;
  void *r = NULL;
  St st = on ? VirtualDevice_CreateAcquireWakeLockRequest(d->vdev, d->wl, &r) : VirtualDevice_CreateReleaseWakeLockRequest(d->vdev, d->wl, &r);
  if (bad(st, on ? "AcquireReq" : "ReleaseReq") || bad(VirtualDevice_Submit(d->vdev, r), "WakeSubmit") || bad(Request_Wait(r), "WakeWait")) return 1;
  Request_Free(r); d->awake = !!on; return 0;
}
// Tachyon: the weights in b are only needed by graphs already bound to it -> load their pending container(s) now (the service
// copies the weights) and free b's memory (b->host = NULL; b stays valid as a handle for g6_set_param / g6_buf_free). Direct: no-op.
int g6_release_host(g6_dev *d, g6_buf *b) {
  (void)d; if (!tach || !b->host) return 0;
  int e = 0; for (struct tcont *c = tconts; c; c = c->next) if (c->p1 == b && !c->loaded) e |= t_load(c);
  if (e) return 1;
  t_unreg(b); munmap(b->host, (b->size + 4095) & ~(size_t)4095); close(b->fd); b->host = NULL; b->fd = -1; return 0;
}
