// g4_program.c — see g4_program.h
#include "g4_program.h"
#include "g4_shared.h"
#include <fcntl.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

struct g4p { g4_model *m; int nin, nout; g4p_io in[G4_MAX_IO], out[G4_MAX_IO]; g4_buf *bi[G4_MAX_IO], *bo[G4_MAX_IO]; int gin[G4_MAX_IO], gout[G4_MAX_IO]; };   // gin[i]: the program's own place of input i
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER; static g4_dev *dev; static int users;   // one connection per process
static _Thread_local char err[320];
const char *g4p_error(void) { return err; }
int g4p_fail(const char *f, ...) { va_list a; va_start(a, f); vsnprintf(err, sizeof err, f, a); va_end(a); return -1; }
#define bad g4p_fail
void g4p_lock(void) { pthread_mutex_lock(&mu); }
void g4p_unlock(void) { pthread_mutex_unlock(&mu); }
g4_dev *g4p_device(void) { return dev; }
g4_dev *g4p_hold(void) { g4p_lock(); if (!dev && !(dev = g4_open())) { g4p_unlock(); bad("cannot open the NPU (the reason is on stderr)"); return NULL; } users++; return dev; }
void g4p_drop(void) { if (!--users) { g4_close(dev); dev = NULL; } }
static const size_t TS[] = { [G4P_F32] = 4, [G4P_F16] = 2, [G4P_I8] = 1, [G4P_U8] = 1, [G4P_I32] = 4, [G4P_I16] = 2 };

// ---- the little of a .tflite that is needed: inputs and outputs of the first graph, with names, shapes and types
typedef struct { const uint8_t *b; size_t n; int bad; } fb;
static uint32_t u32(fb *f, size_t o) { uint32_t v = 0; if (f->n >= 4 && o <= f->n - 4) memcpy(&v, f->b + o, 4); else f->bad = 1; return v; }   // o can be anything: a sum like o + 4 would wrap around
static size_t fld(fb *f, size_t t, int i) {
  size_t vt = t - (size_t)(int32_t)u32(f, t); uint32_t vs = u32(f, vt) & 0xffff; if (4u + 2 * i >= vs || f->bad) return 0;
  uint16_t o = 0; const size_t at = vt + 4 + 2 * (size_t)i; if (at <= f->n - 2) memcpy(&o, f->b + at, 2); else f->bad = 1; return o ? t + o : 0;
}
static size_t ref(fb *f, size_t a) { return a ? a + u32(f, a) : 0; }
static int graph_io(const void *data, size_t n, int out, g4p_io *p) {   // number of them, -1: not a readable .tflite
  fb F = { data, n, 0 }, *f = &F; size_t root = u32(f, 0), subs = ref(f, fld(f, root, 2)); if (!subs || u32(f, subs) != 1) return -1;
  size_t g = ref(f, subs + 4), T = ref(f, fld(f, g, 0)), L = ref(f, fld(f, g, out ? 2 : 1)), O = ref(f, fld(f, g, 3)); int k = L ? (int)u32(f, L) : 0;
  if (f->bad || !T || !O || u32(f, O) != 1 || k > G4_MAX_IO) return -1;   // more than one step: not one finished program
  for (int i = 0; i < k; i++) {
    uint32_t ti = u32(f, L + 4 + 4 * (size_t)i); if (ti >= u32(f, T)) return -1;
    size_t t = ref(f, T + 4 + 4 * (size_t)ti), s = ref(f, fld(f, t, 0)), ty = fld(f, t, 1), nm = ref(f, fld(f, t, 3)); if (ty >= n) return -1;
    const int tt = ty ? f->b[ty] : 0;
    p[i].rank = s ? (int)u32(f, s) : 0; if (p[i].rank > 8 || f->bad) return -1;
    p[i].size = 1; for (int d = 0; d < p[i].rank; d++) { p[i].shape[d] = (int32_t)u32(f, s + 4 + 4 * (size_t)d); if (p[i].shape[d] <= 0) return -1; p[i].size *= (size_t)p[i].shape[d]; }
    switch (tt) { case 0: p[i].type = G4P_F32; break; case 1: p[i].type = G4P_F16; break; case 2: p[i].type = G4P_I32; break; case 3: p[i].type = G4P_U8; break;
      case 7: p[i].type = G4P_I16; break; case 9: p[i].type = G4P_I8; break; default: return -1; }
    p[i].size *= TS[p[i].type]; uint32_t l = nm ? u32(f, nm) : 0; if (l > 95) l = 95; if (f->bad || nm > n - 4 || l > n - 4 - nm) return -1;
    if (l) memcpy(p[i].name, f->b + nm + 4, l); p[i].name[l] = 0;
  }
  return f->bad ? -1 : k;
}
// ports of the file, in the file's order, matched to the program's own order: by name, else by place if every size agrees
static int match(const g4_tensor *t, int nt, g4p_io *p, int np, int *at) {
  if (np != nt) return -1;
  int used[G4_MAX_IO] = { 0 }, ok = 1;
  for (int i = 0; i < np && ok; i++) { at[i] = -1; for (int j = 0; j < nt; j++) if (!used[j] && !strncmp(t[j].name, p[i].name, sizeof t[j].name - 1) && t[j].size == p[i].size) { at[i] = j; used[j] = 1; break; } ok = at[i] >= 0; }
  if (!ok) for (int i = 0; i < np; i++) { if (t[i].size != p[i].size) return -1; at[i] = i; }
  return 0;
}

static void drop(g4p *p) {   // with the lock held
  for (int i = 0; i < p->nin; i++) g4_buf_free(dev, p->bi[i]);
  for (int i = 0; i < p->nout; i++) g4_buf_free(dev, p->bo[i]);
  if (p->m) g4_unload(dev, p->m);
  g4p_drop(); free(p);
}
g4p *g4p_load(const void *data, size_t n) {
  if (!data || n < 64) { bad("no program"); return NULL; }
  g4p *p = calloc(1, sizeof *p); if (!p) { bad("out of memory"); return NULL; }
  int tfl = !memcmp((const char *)data + 4, "TFL3", 4), a = 0, b = 0;
  if (tfl && ((a = graph_io(data, n, 0, p->in)) < 0 || (b = graph_io(data, n, 1, p->out)) < 0)) { free(p); bad("not a finished NPU program: the .tflite has to hold exactly one compiled step"); return NULL; }
  if (!g4p_hold()) { free(p); return NULL; }
  p->m = g4_load(dev, data, n);
  if (!p->m) { bad("%s", g4_last_error(dev)); goto fail; }
  const g4_info *I = g4_model_info(p->m);
  if (!tfl) {   // a bare program knows sizes only
    a = I->nin; b = I->nout;
    for (int io = 0; io < 2; io++) for (int k = 0; k < (io ? b : a); k++) {
      const g4_tensor *t = io ? &I->out[k] : &I->in[k]; g4p_io *q = io ? &p->out[k] : &p->in[k];
      snprintf(q->name, sizeof q->name, "%s", t->name); q->shape[0] = 1; q->shape[1] = t->size / 4; q->rank = 2; q->type = G4P_F32; q->size = t->size; (io ? p->gout : p->gin)[k] = k;
    }
  } else if (match(I->in, I->nin, p->in, a, p->gin) || match(I->out, I->nout, p->out, b, p->gout)) { bad("inputs or outputs of the file do not fit the program inside"); goto fail; }
  p->nin = a; p->nout = b; int ok = 1;
  for (int k = 0; k < a && ok; k++) ok = (p->bi[k] = g4_alloc(dev, p->in[k].size)) != NULL;
  for (int k = 0; k < b && ok; k++) ok = (p->bo[k] = g4_alloc(dev, p->out[k].size)) != NULL;
  if (!ok) { bad("no NPU memory for inputs and outputs: %s", g4_last_error(dev)); goto fail; }
  pthread_mutex_unlock(&mu); return p;
fail:
  drop(p); pthread_mutex_unlock(&mu); return NULL;
}
g4p *g4p_load_file(const char *path) {
  int fd = open(path, O_RDONLY | O_CLOEXEC); struct stat st; if (fd < 0 || fstat(fd, &st) || st.st_size < 64) { if (fd >= 0) close(fd); bad("cannot read %s", path); return NULL; }
  void *m = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0); close(fd); if (m == MAP_FAILED) { bad("cannot map %s", path); return NULL; }
  g4p *p = g4p_load(m, (size_t)st.st_size); munmap(m, (size_t)st.st_size); return p;
}
void g4p_free(g4p *p) { if (!p) return; pthread_mutex_lock(&mu); drop(p); pthread_mutex_unlock(&mu); }
int g4p_nin(const g4p *p) { return p->nin; }
int g4p_nout(const g4p *p) { return p->nout; }
const g4p_io *g4p_in(const g4p *p, int i) { return i >= 0 && i < p->nin ? &p->in[i] : NULL; }
const g4p_io *g4p_out(const g4p *p, int i) { return i >= 0 && i < p->nout ? &p->out[i] : NULL; }
int g4p_run(g4p *p, const void *const *in, void *const *out) {
  g4_buf *gi[G4_MAX_IO], *go[G4_MAX_IO]; pthread_mutex_lock(&mu); int rc = 0;
  for (int k = 0; k < p->nin; k++) { gi[p->gin[k]] = p->bi[k]; memcpy(p->bi[k]->host, in[k], p->in[k].size); g4_flush_range(p->bi[k], 0, p->in[k].size); }
  for (int k = 0; k < p->nout; k++) go[p->gout[k]] = p->bo[k];
  if (g4_run(dev, p->m, gi, go)) rc = bad("%s", g4_last_error(dev));
  for (int k = 0; k < p->nout && !rc; k++) { g4_invalidate(p->bo[k]); memcpy(out[k], p->bo[k]->host, p->out[k].size); }
  pthread_mutex_unlock(&mu); return rc;
}
