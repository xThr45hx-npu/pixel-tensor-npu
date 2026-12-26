// npu_g4.c — libnpu_g4: fully raw Tensor G4 NPU runtime (see include/npu_g4.h).
// Protocol recovered 2026-11-19 by capturing libedgetpu_util.so's ioctl/VII traffic on the G4 (vii_capture.c) and
// reproducing it: every firmware command is VII code 0x0000 with a FlatBuffer descriptor in its own dma-buf; the
// descriptor union type selects the operation (5 = cluster scratch, 6 = wake, 3 = load program, 1 = execute).
// Descriptors are emitted by a minimal back-to-front FlatBuffer builder that follows flatbuffers::FlatBufferBuilder
// semantics (alignment, vtable dedup) and flatc's Create*() field order, so the bytes match the vendor's exactly.
#define _GNU_SOURCE
#include "npu_g4.h"

#include <errno.h>
#include <fcntl.h>
#include <linux/dma-buf.h>
#include <linux/dma-heap.h>
#include <drm/drm.h>
#include <drm/edgetpu_accel.h>
#include <poll.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/eventfd.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <time.h>
#include <unistd.h>

// Speed: full while programs run, low when idle. Every run asks for the top NPU and memory level (6), which ends with the run.
// The wake lock taken by g4_open stays at the vendor library's low level {3, 1}; while there is work a second client holds
// {6, 6} (see "full speed while there is work" below), because small calls in a row otherwise wait for the clocks each time.
// G4_PSTATE=3 is the vendor library's setting (226 MHz instead of 1119 on a Pixel 9, 5x slower, cooler). G4_WL_TPU / G4_WL_MEM
// set a fixed wake lock instead, held until g4_close, idle or not. Never {6, 6} with power state 3: that has stalled the firmware.
#define G4_DEF_WL_TPU 3
#define G4_DEF_WL_MEM 1
#define G4_DEF_PSTATE 6
static struct { int init, ps, ms, wt, wm, fixed; } lv;     // power state and memory state of a run, wake lock {tpu, memory}, lock set by the user
static void levels(void) {
  const char *p = getenv("G4_PSTATE"), *t = getenv("G4_WL_TPU"), *m = getenv("G4_WL_MEM");
  lv.ps = p && *p ? atoi(p) : G4_DEF_PSTATE; lv.ms = m && *m ? atoi(m) : lv.ps == 6 ? 6 : G4_DEF_WL_MEM;
  lv.wt = t && *t ? atoi(t) : G4_DEF_WL_TPU; lv.wm = m && *m ? atoi(m) : G4_DEF_WL_MEM; lv.fixed = t || m; lv.init = 1;
}

// =====================================================================================================================
// FlatBuffer builder (back to front)
// =====================================================================================================================
#define FB_CAP 262144   // big programs: one segment record per external parameter
#define FB_MAXF 32
#define FB_MAXVT 32
typedef struct {
  uint8_t buf[FB_CAP];
  size_t head;                       // data = buf[head .. FB_CAP)
  size_t minalign;
  struct { uint32_t off; uint16_t id; } fl[FB_MAXF]; int nfl;
  uint16_t max_voffset;
  uint32_t vts[FB_MAXVT]; int nvt;   // written vtables, as offsets from the end
  int err;
} fbb;
// One builder per thread, reused: a 256 KB malloc/free per descriptor costs ~10 us on Android. No two are open at once.
static fbb *fb_new(void) {
  static _Thread_local fbb b;
  memset(&b.head, 0, sizeof b - offsetof(fbb, head)); b.head = FB_CAP; b.minalign = 1; return &b;
}
static uint32_t fb_size(const fbb *b) { return (uint32_t)(FB_CAP - b->head); }
static uint8_t *fb_at(fbb *b, uint32_t off) { return b->buf + FB_CAP - off; }   // FlatBufferBuilder::data_at
static void fb_zero(fbb *b, size_t n) { if (n > b->head) { b->err = 1; return; } b->head -= n; memset(b->buf + b->head, 0, n); }
static void fb_bytes(fbb *b, const void *p, size_t n) { if (n > b->head) { b->err = 1; return; } b->head -= n; memcpy(b->buf + b->head, p, n); }
static void fb_prealign(fbb *b, size_t len, size_t align) {
  if (align > b->minalign) b->minalign = align;
  fb_zero(b, (size_t)(-(fb_size(b) + len)) & (align - 1));
}
static void fb_align(fbb *b, size_t n) { fb_prealign(b, 0, n); }
static uint32_t fb_scalar(fbb *b, const void *p, size_t n) { fb_align(b, n); fb_bytes(b, p, n); return fb_size(b); }
static uint32_t fb_refer(fbb *b, uint32_t off) { fb_align(b, 4); return fb_size(b) - off + 4; }
static uint32_t fb_vec_end(fbb *b, uint32_t len) { return fb_scalar(b, &len, 4); }
// vector of inline elements (structs / scalars): elements given in memory order
static uint32_t fb_vec_inline(fbb *b, const void *elems, uint32_t len, size_t esize, size_t align) {
  fb_prealign(b, len * esize, 4); fb_prealign(b, len * esize, align);
  fb_bytes(b, elems, len * esize); return fb_vec_end(b, len);
}
static uint32_t fb_vec_offsets(fbb *b, const uint32_t *offs, uint32_t len) {
  fb_prealign(b, len * 4, 4);
  for (uint32_t i = len; i-- > 0;) { uint32_t r = fb_refer(b, offs[i]); fb_bytes(b, &r, 4); }
  return fb_vec_end(b, len);
}
static uint32_t fb_vec_bytes_aligned(fbb *b, const void *p, uint32_t len, size_t align) {   // ForceVectorAlignment + CreateVector<uint8_t>
  fb_prealign(b, len, align); fb_prealign(b, len, 4); fb_bytes(b, p, len); return fb_vec_end(b, len);
}
static uint32_t fb_start(fbb *b) { b->nfl = 0; b->max_voffset = 0; return fb_size(b); }
static void fb_track(fbb *b, uint16_t id, uint32_t off) {
  uint16_t vo = (uint16_t)(4 + 2 * id);
  if (b->nfl < FB_MAXF) { b->fl[b->nfl].off = off; b->fl[b->nfl].id = vo; b->nfl++; } else b->err = 1;
  if (vo > b->max_voffset) b->max_voffset = vo;
}
static void fb_add_u8(fbb *b, uint16_t id, uint8_t v) { fb_track(b, id, fb_scalar(b, &v, 1)); }
static void fb_add_u16(fbb *b, uint16_t id, uint16_t v) { fb_track(b, id, fb_scalar(b, &v, 2)); }
static void fb_add_u32(fbb *b, uint16_t id, uint32_t v) { fb_track(b, id, fb_scalar(b, &v, 4)); }
static void fb_add_u64(fbb *b, uint16_t id, uint64_t v) { fb_track(b, id, fb_scalar(b, &v, 8)); }
static void fb_add_off(fbb *b, uint16_t id, uint32_t off) { uint32_t r = fb_refer(b, off); fb_bytes(b, &r, 4); fb_track(b, id, fb_size(b)); }
static void fb_add_struct(fbb *b, uint16_t id, const void *p, size_t n, size_t align) { fb_align(b, align); fb_bytes(b, p, n); fb_track(b, id, fb_size(b)); }
static uint32_t fb_end(fbb *b, uint32_t start) {
  int32_t zero = 0; uint32_t loc = fb_scalar(b, &zero, 4);
  uint16_t vsz = (uint16_t)(b->max_voffset + 2); if (vsz < 4) vsz = 4;
  fb_zero(b, vsz); if (b->err) return 0;
  uint8_t *vt = b->buf + b->head; uint16_t osz = (uint16_t)(loc - start);
  memcpy(vt, &vsz, 2); memcpy(vt + 2, &osz, 2);
  for (int i = 0; i < b->nfl; i++) { uint16_t pos = (uint16_t)(loc - b->fl[i].off); memcpy(vt + b->fl[i].id, &pos, 2); }
  b->nfl = 0; b->max_voffset = 0;
  uint32_t use = fb_size(b);
  for (int i = 0; i < b->nvt; i++) {
    const uint8_t *vt2 = fb_at(b, b->vts[i]); uint16_t s2; memcpy(&s2, vt2, 2);
    if (s2 != vsz || memcmp(vt2, vt, vsz)) continue;
    use = b->vts[i]; b->head += fb_size(b) - loc;   // pop the new vtable
    break;
  }
  if (use == fb_size(b)) { if (b->nvt < FB_MAXVT) b->vts[b->nvt++] = use; }
  int32_t so = (int32_t)use - (int32_t)loc; memcpy(fb_at(b, loc), &so, 4);
  return loc;
}
static size_t fb_finish(fbb *b, uint32_t root, uint8_t *out, size_t cap) {
  fb_prealign(b, 4, b->minalign); uint32_t r = fb_refer(b, root); fb_bytes(b, &r, 4);
  size_t n = fb_size(b); if (b->err || n > cap) return 0;
  memcpy(out, b->buf + b->head, n); return n;
}
static uint32_t fb_vec_empty(fbb *b) { return fb_vec_inline(b, NULL, 0, 4, 4); }

// root = { f0: [empty], f1: union type, f2: union value }; flatc adds f2, f0, then f1
static uint32_t root_table(fbb *b, uint32_t empty, uint8_t type, uint32_t val) {
  uint32_t s = fb_start(b); fb_add_off(b, 2, val); fb_add_off(b, 0, empty); fb_add_u8(b, 1, type); return fb_end(b, s);
}

size_t g4_desc_scratch(uint8_t *out, size_t cap, uint64_t va, uint64_t size) {
  fbb *b = fb_new();
  uint32_t e = fb_vec_empty(b); uint64_t r[2] = { va, size };
  uint32_t v = fb_vec_inline(b, r, 1, 16, 8);
  uint32_t s = fb_start(b); fb_add_off(b, 0, v); uint32_t t = fb_end(b, s);
  size_t n = fb_finish(b, root_table(b, e, 5, t), out, cap); return n;
}
static size_t desc_wake(uint8_t *out, size_t cap, int wt, int wm) {   // {tpu, memory} wake-lock power levels
  fbb *b = fb_new();
  uint32_t e = fb_vec_empty(b);
  uint32_t s = fb_start(b); fb_add_u16(b, 1, (uint16_t)wm); fb_add_u16(b, 0, (uint16_t)wt); uint32_t t = fb_end(b, s);
  size_t n = fb_finish(b, root_table(b, e, 6, t), out, cap); return n;
}
size_t g4_desc_wake(uint8_t *out, size_t cap) { if (!lv.init) levels(); return desc_wake(out, cap, lv.wt, lv.wm); }
// nested "external buffers" FlatBuffer: R{ f0: [X{ f0: [Seg{f1 index, f2 {va,size}}] }] (or empty), f1: [] }
static size_t inner_fb(uint8_t *out, size_t cap, const g4_segva *seg, int nseg, int with_x) {
  fbb *b = fb_new();
  uint32_t xv;
  if (with_x) {
    uint32_t so[G4_MAX_SEG]; if (nseg > G4_MAX_SEG) { return 0; }
    for (int i = 0; i < nseg; i++) {
      uint64_t r[2] = { seg[i].va, seg[i].size };
      uint32_t s = fb_start(b); fb_add_struct(b, 2, r, 16, 8); fb_add_u32(b, 1, seg[i].index); so[i] = fb_end(b, s);
    }
    uint32_t sv = fb_vec_offsets(b, so, (uint32_t)nseg);
    uint32_t s = fb_start(b); fb_add_off(b, 0, sv); uint32_t x = fb_end(b, s);
    xv = fb_vec_offsets(b, &x, 1);
  } else xv = fb_vec_empty(b);
  uint32_t e = fb_vec_empty(b);
  uint32_t s = fb_start(b); fb_add_off(b, 1, e); fb_add_off(b, 0, xv); uint32_t r = fb_end(b, s);
  size_t n = fb_finish(b, r, out, cap); return n;
}
size_t g4_desc_load(uint8_t *out, size_t cap, uint64_t exec_va, uint64_t exec_size, const g4_segva *seg, int nseg) {
  uint8_t *in = malloc(65536); if (!in) return 0;
  size_t ni = inner_fb(in, 65536, seg, nseg, 1); if (!ni) { free(in); return 0; }
  fbb *b = fb_new();
  uint32_t e = fb_vec_empty(b);
  uint32_t nv = fb_vec_bytes_aligned(b, in, (uint32_t)ni, 16);
  uint64_t x[2] = { exec_va, exec_size };
  uint32_t s = fb_start(b); fb_add_off(b, 2, nv); fb_add_struct(b, 0, x, 16, 8); uint32_t t = fb_end(b, s);
  size_t n = fb_finish(b, root_table(b, e, 3, t), out, cap); free(in); return n;
}
size_t g4_desc_unload(uint8_t *out, size_t cap, uint64_t token) {   // root type 4 {token} — captured from vendor UnregisterGraph
  fbb *b = fb_new();
  uint32_t e = fb_vec_empty(b);
  uint32_t s = fb_start(b); fb_add_u64(b, 0, token); uint32_t t = fb_end(b, s);
  size_t n = fb_finish(b, root_table(b, e, 4, t), out, cap); return n;
}
size_t g4_desc_exec(uint8_t *out, size_t cap, uint64_t token, const g4_iova *in, int nin, const g4_iova *out_io, int nout) {
  uint8_t inner[256]; size_t ni = inner_fb(inner, sizeof inner, NULL, 0, 0); if (!ni) return 0;
  fbb *b = fb_new();
  uint32_t e = fb_vec_empty(b);
  uint32_t iv = fb_vec_inline(b, in, (uint32_t)nin, 16, 8);
  uint32_t ov = fb_vec_inline(b, out_io, (uint32_t)nout, 16, 8);
  uint32_t nv = fb_vec_bytes_aligned(b, inner, (uint32_t)ni, 16);
  uint32_t e2 = fb_vec_empty(b);
  uint32_t s = fb_start(b);
  fb_add_u64(b, 3, 2); fb_add_u64(b, 2, token);
  fb_add_off(b, 12, e2); fb_add_u32(b, 11, 0xffffffffu); fb_add_off(b, 10, nv); fb_add_off(b, 1, ov); fb_add_off(b, 0, iv);
  // field 8 is the power state the graph runs at (6 = top, as Google's Gemma runtime asks for), field 9 the memory's
  if (!lv.init) levels();
  fb_add_u16(b, 9, (uint16_t)lv.ms); fb_add_u16(b, 8, (uint16_t)lv.ps);
  uint32_t t = fb_end(b, s);
  size_t n = fb_finish(b, root_table(b, e, 1, t), out, cap); return n;
}

// =====================================================================================================================
// DGC0 v5 parser (bounds-checked; the file is untrusted input)
// =====================================================================================================================
typedef struct { const uint8_t *p; size_t n; int bad; } rd_t;
static uint32_t ru32(rd_t *r, size_t o) { if (o + 4 > r->n) { r->bad = 1; return 0; } uint32_t v; memcpy(&v, r->p + o, 4); return v; }
static uint16_t ru16(rd_t *r, size_t o) { if (o + 2 > r->n) { r->bad = 1; return 0; } uint16_t v; memcpy(&v, r->p + o, 2); return v; }
static uint8_t ru8(rd_t *r, size_t o) { if (o >= r->n) { r->bad = 1; return 0; } return r->p[o]; }
static size_t fld(rd_t *r, size_t t, int i) {   // absolute position of field i of table t, 0 if absent
  int32_t so = (int32_t)ru32(r, t); size_t vt = t - (size_t)(int64_t)so;
  if (r->bad || vt >= r->n) { r->bad = 1; return 0; }
  uint16_t vs = ru16(r, vt); if (4 + 2 * (size_t)i >= vs) return 0;
  uint16_t fo = ru16(r, vt + 4 + 2 * (size_t)i); return fo ? t + fo : 0;
}
static size_t deref(rd_t *r, size_t a) { if (!a) { r->bad = 1; return 0; } size_t t = a + ru32(r, a); if (t >= r->n) r->bad = 1; return t; }
static uint32_t vlen(rd_t *r, size_t v) { uint32_t n = ru32(r, v); if (v + 4 + (size_t)n > r->n) r->bad = 1; return n; }
static size_t velem(rd_t *r, size_t v, uint32_t k) { return deref(r, v + 4 + 4 * (size_t)k); }
static void rstr(rd_t *r, size_t a, char *dst, size_t cap) {
  dst[0] = 0; if (!a) return; size_t s = deref(r, a); uint32_t n = ru32(r, s);
  if (r->bad || s + 4 + n > r->n) { r->bad = 1; return; }
  if (n >= cap) n = (uint32_t)cap - 1; memcpy(dst, r->p + s + 4, n); dst[n] = 0;
}
static uint32_t fu32(rd_t *r, size_t t, int i, uint32_t def) { size_t a = fld(r, t, i); return a ? ru32(r, a) : def; }
static uint8_t fu8(rd_t *r, size_t t, int i, uint8_t def) { size_t a = fld(r, t, i); return a ? ru8(r, a) : def; }

static size_t find_base(const uint8_t *p, size_t n) {
  for (size_t k = 4; k + 4 <= n && k < 65536; k++) if (!memcmp(p + k, "DGC0", 4)) return k - 4;
  return (size_t)-1;
}
#define PERR(...) do { if (err) snprintf(err, errlen, __VA_ARGS__); return -1; } while (0)
static int parse(const void *dgc, size_t n, g4_info *info, char *err, size_t errlen, int ext);
int g4_parse(const void *dgc, size_t n, g4_info *info, char *err, size_t errlen) { return parse(dgc, n, info, err, errlen, 0); }
int g4_parse_ext(const void *dgc, size_t n, g4_info *info, char *err, size_t errlen) { return parse(dgc, n, info, err, errlen, 1); }
static int parse(const void *dgc, size_t n, g4_info *info, char *err, size_t errlen, int ext) {
  memset(info, 0, sizeof *info);
  size_t base = find_base(dgc, n); if (base == (size_t)-1) PERR("no DGC0 file identifier in the first 64 KB");
  rd_t R = { (const uint8_t *)dgc + base, n - base, 0 }, *r = &R;
  info->wrapper = base;
  size_t root = ru32(r, 0); if (r->bad || root >= r->n) PERR("bad root offset");
  info->version = fu32(r, root, 3, 0);
  size_t dv = deref(r, fld(r, root, 0)); if (r->bad) PERR("outer field 0 (DWS0) missing");
  info->exec_off = dv + 4; info->exec_size = vlen(r, dv);
  if (r->bad || memcmp(r->p + info->exec_off + 4, "DWS0", 4)) PERR("field 0 is not a DWS0 executable");
  rd_t D = { r->p + info->exec_off, (size_t)info->exec_size, 0 }, *d = &D;
  size_t dr = ru32(d, 0);
  size_t gv = deref(d, fld(d, dr, 3)); uint32_t ng = vlen(d, gv); if (d->bad || ng < 1) PERR("DWS0 has no graphs");
  if (ng > 1) PERR("%u graphs in DWS0: multi-graph models not solved yet", ng);
  size_t g = velem(d, gv, 0);
  size_t vals = deref(d, fld(d, g, 0)); uint32_t nv = vlen(d, vals); if (d->bad) PERR("graph values missing");
  // executable: the (single) tpu_offload op (kind 2)
  size_t ov = deref(d, fld(d, g, 3)); uint32_t nop = vlen(d, ov); size_t ex = 0; int ntpu = 0;
  for (uint32_t k = 0; k < nop && !d->bad; k++) {
    size_t op = velem(d, ov, k); if (fu8(d, op, 0, 0) != 2) continue;
    ntpu++; size_t pl = deref(d, fld(d, op, 1)); size_t ev = deref(d, fld(d, pl, 0)); size_t ea = ev + 4;
    size_t er = ea + ru32(d, ea); size_t xv = deref(d, fld(d, er, 1));
    if (vlen(d, xv) != 1) PERR("tpu op with %u executables: not solved yet", vlen(d, xv));
    ex = velem(d, xv, 0);
  }
  if (d->bad || !ex) PERR("no tpu_offload executable found");
  int multi = info->steps = ntpu;   // > 1: several NPU programs with helper steps between them; only Google's service knows how to run those
  multi = multi > 1;
  rstr(d, fld(d, ex, 0), info->exec_name, sizeof info->exec_name);
  info->cluster = fu32(d, ex, 24, 0);
  if (multi) for (int io = 0; io < 2; io++) {   // the graph's own inputs and outputs, not those of one program
    size_t lv = fld(d, g, io ? 2 : 1); if (!lv) continue;
    lv = deref(d, lv); uint32_t nl = vlen(d, lv); if (nl > G4_MAX_IO) PERR("%u graph values > G4_MAX_IO", nl);
    for (uint32_t k = 0; k < nl; k++) {
      uint32_t vi = fu32(d, velem(d, lv, k), 0, 0); if (vi >= nv) PERR("graph value %u of %u", vi, nv);
      size_t v = velem(d, vals, vi); g4_tensor *t = io ? &info->out[k] : &info->in[k]; uint8_t ty = fu8(d, v, 1, 0);
      uint64_t sz = ty == 7 || ty == 4 ? 4 : ty == 1 || ty == 2 ? 1 : 0; if (!sz) PERR("graph value %u: element type %u not known", vi, ty);   // f32, i32, i8, u8
      size_t dims = deref(d, fld(d, v, 0)); for (uint32_t q = 0; q < vlen(d, dims) && !d->bad; q++) sz *= ru32(d, dims + 4 + 4 * q);
      if (sz > 0xffffffffu) PERR("graph value %u: too large", vi);
      t->layer_off = 0; t->size = (uint32_t)sz; rstr(d, fld(d, v, 2), t->name, sizeof t->name);
    }
    if (io) info->nout = (int)nl; else info->nin = (int)nl;
  } else for (int io = 0; io < 2; io++) {
    size_t lv = fld(d, ex, io ? 4 : 3); if (!lv) continue;
    lv = deref(d, lv); uint32_t nl = vlen(d, lv); if (nl > G4_MAX_IO) PERR("%u layers > G4_MAX_IO", nl);
    for (uint32_t k = 0; k < nl; k++) {
      size_t L = velem(d, lv, k); g4_tensor *t = io ? &info->out[k] : &info->in[k];
      t->layer_off = fu32(d, L, 0, 0); t->size = fu32(d, L, 1, 0); rstr(d, fld(d, L, 2), t->name, sizeof t->name);
    }
    if (io) info->nout = (int)nl; else info->nin = (int)nl;
  }
  // The graph can declare inputs its executable does not read (e.g. the last layer's K/V in a prefill program). They are not
  // among the executable's layers, but the firmware counts them: list the graph's inputs, in the graph's order.
  size_t gi = fld(d, g, 1); gi = gi ? deref(d, gi) : 0; uint32_t ngi = gi ? vlen(d, gi) : 0;
  if (!d->bad && ngi > (uint32_t)info->nin) {
    if (ngi > G4_MAX_IO) PERR("%u graph inputs > G4_MAX_IO", ngi);
    static _Thread_local g4_tensor in[G4_MAX_IO]; int found = 0;
    for (uint32_t k = 0; k < ngi; k++) {
      uint32_t vi = fu32(d, velem(d, gi, k), 0, 0); if (vi >= nv) PERR("graph input %u: value %u of %u", k, vi, nv);
      size_t v = velem(d, vals, vi); memset(&in[k], 0, sizeof in[k]); rstr(d, fld(d, v, 2), in[k].name, sizeof in[k].name);
      int l = 0; while (l < info->nin && strcmp(info->in[l].name, in[k].name)) l++;
      if (l < info->nin) { in[k] = info->in[l]; found++; continue; }
      uint8_t ty = fu8(d, v, 1, 0); uint64_t sz = ty == 7 ? 4 : ty == 1 ? 1 : 0;   // f32, int8
      if (!sz) PERR("unused input %s: element type %u not known", in[k].name, ty);
      size_t dims = deref(d, fld(d, v, 0)); for (uint32_t q = 0; q < vlen(d, dims) && !d->bad; q++) sz *= ru32(d, dims + 4 + 4 * q);
      if (sz > 0xffffffffu) PERR("unused input %s: too large", in[k].name);
      in[k].size = (uint32_t)sz;
    }
    if (found != info->nin) PERR("%d of %d executable inputs found among the graph's %u", found, info->nin, ngi);
    memcpy(info->in, in, ngi * sizeof *in); info->nin = (int)ngi;
  }
  // external segments: graph values of kind 2 (blob) stored outside DWS0 (storage 5), packed after the FlatBuffer
  uint64_t off = info->exec_off + info->exec_size, align = fu32(r, root, 6, 64);
  if (!align || (align & (align - 1))) align = 64;
  for (uint32_t k = 0; k < nv && !d->bad; k++) {
    size_t v = velem(d, vals, k);
    uint8_t storage = fu8(d, v, 5, 0);
    if (fu8(d, v, 1, 0) != 2 || (storage != 5 && storage != 3)) continue;
    if (multi && storage == 3) continue;   // values handed from step to step: the service makes them itself
    if (info->nseg >= G4_MAX_SEG) PERR("too many external segments");
    size_t dims = deref(d, fld(d, v, 0)); if (vlen(d, dims) != 1) PERR("segment value %u: unexpected dims", k);
    g4_seg *s = &info->seg[info->nseg++];
    s->index = k; s->size = ru32(d, dims + 4); s->scratch = storage == 3; rstr(d, fld(d, v, 2), s->name, sizeof s->name);
    if (s->scratch) continue;   // runtime scratch: no file bytes
    if (ext) { s->external = 1; continue; }
    off = (off + align - 1) & ~(align - 1);
    s->off = off; off += s->size;
    if (off > r->n) PERR("segment %s [0x%llx+0x%llx] past end of file (0x%zx)", s->name,
                         (unsigned long long)s->off, (unsigned long long)s->size, r->n);
  }
  if (d->bad || r->bad) PERR("truncated / malformed DGC0");
  return 0;
}

// =====================================================================================================================
// device
// =====================================================================================================================
#define ED_IO(nr) _IO(0xED, nr)
#define ED_IOR(nr, sz) _IOC(_IOC_READ, 0xED, nr, sz)
#define ED_IOW(nr, sz) _IOC(_IOC_WRITE, 0xED, nr, sz)
#define ED_IOWR(nr, sz) _IOC(_IOC_READ | _IOC_WRITE, 0xED, nr, sz)
#define EDGETPU_SET_EVENTFD ED_IOW(0x05, 8)
#define EDGETPU_CREATE_GROUP ED_IOW(0x06, 20)
#define EDGETPU_FINALIZE_GROUP ED_IO(0x08)
#define EDGETPU_MAP_CPU_NONACCESSIBLE (1u << 3)   // MAP flag: the address may be above 4 GB
#define EDGETPU_MAP_DMABUF ED_IOWR(0x11, 40)
#define EDGETPU_UNMAP_DMABUF ED_IOW(0x12, 40)
#define EDGETPU_ACQUIRE_WAKELOCK ED_IO(0x1a)
#define EDGETPU_FW_VERSION ED_IOR(0x1b, 16)
#define EDGETPU_VII_COMMAND ED_IOWR(0x23, 80)
#define EDGETPU_VII_RESPONSE ED_IOWR(0x24, 24)
struct map_dmabuf { uint64_t offset, size, device_address; int32_t dmabuf_fd; uint32_t flags, die_index, pad; };
struct vii_resp { uint64_t seq; uint16_t code; int8_t cluster; uint8_t rsvd; uint32_t client_id; uint64_t retval; };

// One kernel driver for the NPU. g4_open picks it at run time; everything above this table is the same on all of them.
struct g4_transport {
  int cached;                     // buffers are CPU-cached dma-bufs that need syncing; else flush / invalidate do nothing
  int (*open)(g4_dev *d);         // d->fd is open: 0 = ready for commands, scratch and desc buffers allocated
  int (*buf_init)(g4_dev *d, g4_buf *b, size_t size, uint32_t flags, uint32_t die, int uncached);
  void (*buf_fini)(g4_dev *d, g4_buf *b);
  int64_t (*send)(g4_dev *d, uint64_t desc_va, size_t dlen, uint8_t prio, uint8_t qos, uint8_t cl, uint8_t b12, int nofence);
  int (*wait)(g4_dev *d, uint64_t seq);
};

#define G4_RING 64                // in-flight async commands (one 4 KB descriptor buffer each)
struct g4_dev {
  const struct g4_transport *tr;
  int fd, efd0, efd1; uint64_t seq, retval; int timeout_ms;
  uint32_t fw[4];
  g4_buf scratch[2], desc;
  g4_buf ring[G4_RING]; int nring;                       // async descriptor buffers, slot = seq % G4_RING
#define G4_RESP 4096              // response records (by seq % G4_RESP): a seq can be waited until 4096 newer commands
  uint64_t r_seq[G4_RESP], r_retval[G4_RESP]; uint32_t r_code[G4_RESP]; uint8_t r_done[G4_RESP];
  uint64_t r_job[G4_RESP];                                // accel: the kernel's job ID for each seq
  uint64_t inflight[G4_RING]; int ninfl; long n_busy;     // submitted, not yet waited; EBUSY retries
  struct t_dev *t; g4_model *models;                     // Tachyon: the service client; the loaded programs
  int pw;                                                // runs of this client keep the speed up (pw_touch)
  char err[256];
};
struct g4_model { g4_info info; g4_buf dgc, desc, scr[G4_MAX_SEG]; uint64_t token; int view; struct t_model *t; uint64_t rid; g4_model *next; };   // view: dgc/desc/scr alias another model / the device

double g4_now_ms(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
static void seterr(g4_dev *d, const char *fmt, ...) {
  va_list ap; va_start(ap, fmt); vsnprintf(d->err, sizeof d->err, fmt, ap); va_end(ap);
  if (getenv("G4_VERBOSE")) fprintf(stderr, "libnpu_g4: %s\n", d->err);
}
const char *g4_last_error(const g4_dev *d) { return d->err; }
uint64_t g4_last_retval(const g4_dev *d) { return d->retval; }
uint32_t g4_fw_version(g4_dev *d, int i) { return (i >= 0 && i < 4) ? d->fw[i] : 0; }

static void bsync(g4_buf *b, uint64_t fl) {
  if (!b->tr->cached || b->fd < 0) return;
  struct dma_buf_sync s = { fl }; ioctl(b->fd, DMA_BUF_IOCTL_SYNC, &s);
}
void g4_flush(g4_buf *b) { bsync(b, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE); bsync(b, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE); }
// Clean just the lines written to the point of coherency, as the dma-buf sync above does for the whole buffer; Linux lets
// user space issue DC CVAC and read CTR_EL0 on arm64. Anything else falls back to the whole-buffer sync.
void g4_flush_range(g4_buf *b, size_t off, size_t len) {
  if (!b->tr->cached || b->fd < 0) return;
#if defined(__aarch64__)
  uint64_t ctr; __asm__ volatile("mrs %0, ctr_el0" : "=r"(ctr));
  uintptr_t line = (uintptr_t)4 << ((ctr >> 16) & 0xf), p = ((uintptr_t)b->host + off) & ~(line - 1), e = (uintptr_t)b->host + off + len;
  for (; p < e; p += line) __asm__ volatile("dc cvac, %0" : : "r"(p) : "memory");
  __asm__ volatile("dsb sy" : : : "memory");
#else
  (void)off; (void)len; g4_flush(b);
#endif
}
void g4_invalidate(g4_buf *b) { bsync(b, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ); bsync(b, DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ); }

static int buf_init(g4_dev *d, g4_buf *b, size_t size, uint32_t flags, uint32_t die) { return d->tr->buf_init(d, b, size, flags, die, 0); }
static void buf_fini(g4_dev *d, g4_buf *b) { if (b->host && (b->fd >= 0 || d->t)) d->tr->buf_fini(d, b); }
static void put(g4_buf *b, const void *src, size_t n) {
  bsync(b, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
  memcpy(b->host, src, n); if (n < b->len) memset((uint8_t *)b->host + n, 0, b->len - n);
  bsync(b, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
}
static uint32_t pow2(size_t n) { uint32_t p = 64; while (p < n) p <<= 1; return p; }

// ---- vendor driver (/dev/edgetpu, stock Android): dma-heap buffers, VII command / response ioctls
static int heap_alloc(g4_dev *d, g4_buf *b, size_t size, int uncached) {   // a dma-buf from the system heap, mapped into this process
  const char *heap = uncached ? "/dev/dma_heap/system-uncached" : "/dev/dma_heap/system";
  memset(b, 0, sizeof *b); b->fd = -1; b->tr = d->tr;
  size_t len = (size + 4095) & ~(size_t)4095; if (!len) len = 4096;
  int h = open(heap, O_RDONLY | O_CLOEXEC); if (h < 0) { seterr(d, "%s: %s", heap, strerror(errno)); return -1; }
  struct dma_heap_allocation_data a = { .len = len, .fd_flags = O_RDWR | O_CLOEXEC };
  int rc = ioctl(h, DMA_HEAP_IOCTL_ALLOC, &a); close(h);
  if (rc) { seterr(d, "DMA_HEAP_IOCTL_ALLOC %zu: %s", len, strerror(errno)); return -1; }
  b->fd = (int)a.fd; b->size = size; b->len = len;
  b->host = mmap(NULL, len, PROT_READ | PROT_WRITE, MAP_SHARED, b->fd, 0);
  if (b->host == MAP_FAILED) { b->host = NULL; seterr(d, "mmap dma-buf: %s", strerror(errno)); close(b->fd); b->fd = -1; return -1; }
  return 0;
}
static int vendor_buf_init(g4_dev *d, g4_buf *b, size_t size, uint32_t flags, uint32_t die, int uncached) {
  if (heap_alloc(d, b, size, uncached)) return -1;
  size_t len = b->len;
  struct map_dmabuf m = { .size = len, .dmabuf_fd = b->fd, .flags = flags, .die_index = die };
  if (ioctl(d->fd, EDGETPU_MAP_DMABUF, &m)) {
    seterr(d, "MAP_DMABUF len 0x%zx flags 0x%x: %s", len, flags, strerror(errno));
    munmap(b->host, len); close(b->fd); b->host = NULL; b->fd = -1; return -1;
  }
  b->va = m.device_address; return 0;
}
static void vendor_buf_fini(g4_dev *d, g4_buf *b) {
  struct map_dmabuf m = { .size = b->len, .device_address = b->va, .dmabuf_fd = b->fd };
  if (d && d->fd >= 0) ioctl(d->fd, EDGETPU_UNMAP_DMABUF, &m);   // best effort; fd close also tears the mapping down
  munmap(b->host, b->len); close(b->fd); b->host = NULL; b->fd = -1;
}
// VII commands: send (returns seq), then wait for that seq's response. Responses can arrive for other in-flight seqs (async
// submissions); they are recorded by slot so any order of waits works.
static int vendor_wait(g4_dev *d, uint64_t seq);
static int64_t vendor_send(g4_dev *d, uint64_t desc_va, size_t dlen, uint8_t prio, uint8_t qos, uint8_t cl, uint8_t b12, int nofence) {
  uint8_t c[80] = { 0 }; uint64_t seq = d->seq++; uint32_t dsz = pow2(dlen);
  memcpy(c, &seq, 8); c[10] = prio; c[12] = b12; memcpy(c + 16, &desc_va, 8); memcpy(c + 24, &dsz, 4);
  if (nofence) memset(c + 32, 0xff, 8);
  c[44] = qos; c[45] = cl;
  d->r_done[seq % G4_RESP] = 0; d->r_seq[seq % G4_RESP] = seq;
  while (ioctl(d->fd, EDGETPU_VII_COMMAND, c)) {
    if (errno == EBUSY && d->ninfl) {                   // firmware queue full: wait for the oldest queued command, retry
      int o = 0; for (int i = 1; i < d->ninfl; i++) if (d->inflight[i] < d->inflight[o]) o = i;
      uint64_t s = d->inflight[o]; d->inflight[o] = d->inflight[--d->ninfl]; d->n_busy++;
      if (vendor_wait(d, s)) return -1;
      continue;
    }
    seterr(d, "VII_COMMAND seq %llu: %s", (unsigned long long)seq, strerror(errno)); return -1;
  }
  return (int64_t)seq;
}
static int vendor_wait(g4_dev *d, uint64_t seq) {
  const int k = (int)(seq % G4_RESP); double t0 = g4_now_ms();
  for (;;) {
    if (d->r_done[k] && d->r_seq[k] == seq) {          // completion stays recorded until the slot is reused: waiting twice is fine
      d->retval = d->r_retval[k];
      if (d->r_code[k]) { seterr(d, "VII seq %llu: firmware code 0x%x retval 0x%llx", (unsigned long long)seq, d->r_code[k], (unsigned long long)d->r_retval[k]); return -1; }
      return 0;
    }
    struct vii_resp r = { 0 };
    if (!ioctl(d->fd, EDGETPU_VII_RESPONSE, &r)) {
      const int j = (int)(r.seq % G4_RESP);
      if (d->r_seq[j] == r.seq) { d->r_done[j] = 1; d->r_code[j] = r.code; d->r_retval[j] = r.retval; }   // else stale (timed out earlier)
      continue;
    }
    if (errno != ENOENT) { seterr(d, "VII_RESPONSE: %s", strerror(errno)); return -1; }
    struct pollfd p[2] = { { d->efd0, POLLIN, 0 }, { d->efd1, POLLIN, 0 } };
    if (poll(p, 2, 50) > 0) {
      uint64_t x; if (p[0].revents & POLLIN) { if (read(d->efd0, &x, 8) < 0) {} }
      if (p[1].revents & POLLIN) { if (read(d->efd1, &x, 8) < 0) {} seterr(d, "VII seq %llu: fatal-error event from firmware", (unsigned long long)seq); return -1; }
    }
    if (g4_now_ms() - t0 > d->timeout_ms) { seterr(d, "VII seq %llu: no response in %d ms", (unsigned long long)seq, d->timeout_ms); return -1; }
  }
}
static int vendor_open(g4_dev *d) {
  uint8_t grp[20] = { 0x0c, 0, 0, 0, 0x06, 0, 0, 0, 0x30, 0, 0, 0, 0x18, 0, 0, 0, 0x58, 0, 0, 0 };   // cmdq 12, respq 6, 48 B, 24 B
  d->efd0 = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK); d->efd1 = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  int32_t ev0[2] = { 0, d->efd0 }, ev1[2] = { 1, d->efd1 };
  if (ioctl(d->fd, EDGETPU_CREATE_GROUP, grp)) { seterr(d, "CREATE_GROUP: %s", strerror(errno)); return -1; }
  if (ioctl(d->fd, EDGETPU_SET_EVENTFD, ev0)) { seterr(d, "SET_EVENTFD 0: %s", strerror(errno)); return -1; }
  if (ioctl(d->fd, EDGETPU_FINALIZE_GROUP)) { seterr(d, "_IO 0x08: %s", strerror(errno)); return -1; }
  if (ioctl(d->fd, EDGETPU_SET_EVENTFD, ev1)) { seterr(d, "SET_EVENTFD 1: %s", strerror(errno)); return -1; }
  for (int i = 0; i < 2; i++) if (buf_init(d, &d->scratch[i], 0x80000, 4, 0)) return -1;
  if (ioctl(d->fd, EDGETPU_ACQUIRE_WAKELOCK)) { seterr(d, "_IO 0x1a (wake lock): %s", strerror(errno)); return -1; }
  if (ioctl(d->fd, EDGETPU_FW_VERSION, d->fw)) memset(d->fw, 0, sizeof d->fw);
  return buf_init(d, &d->desc, 4096, 0, 0xffffffffu);
}
static const struct g4_transport vendor_transport = {
  .cached = 1, .open = vendor_open, .buf_init = vendor_buf_init, .buf_fini = vendor_buf_fini,
  .send = vendor_send, .wait = vendor_wait,
};
// ---- mainline DRM accel driver (/dev/accel/accel*): GEM buffers (write-combined to the CPU, so no cache maintenance) and the
// submit/wait ioctls. The kernel sets each command's sequence number and client ID; the rest is passed through.
static int accel_buf_init(g4_dev *d, g4_buf *b, size_t size, uint32_t flags, uint32_t die, int uncached) {
  (void)die; (void)uncached;
  memset(b, 0, sizeof *b); b->fd = -1; b->tr = d->tr;
  size_t len = (size + 4095) & ~(size_t)4095; if (!len) len = 4096;
  // I/O buffers may sit above 4 GB, which leaves the 32-bit window to programs. Kernels without the flag refuse it.
  struct drm_edgetpu_create_bo c = { .size = len, .flags = (flags & EDGETPU_MAP_CPU_NONACCESSIBLE) ? DRM_EDGETPU_BO_HIGH : 0 };
  int rc = ioctl(d->fd, DRM_IOCTL_EDGETPU_CREATE_BO, &c);
  if (rc && errno == EINVAL && c.flags) { c.flags = 0; rc = ioctl(d->fd, DRM_IOCTL_EDGETPU_CREATE_BO, &c); }
  if (rc) { seterr(d, "CREATE_BO %zu: %s", len, strerror(errno)); return -1; }
  b->host = mmap(NULL, len, PROT_READ | PROT_WRITE, MAP_SHARED, d->fd, (off_t)c.offset);
  if (b->host == MAP_FAILED) {
    struct drm_gem_close gc = { .handle = c.handle };
    b->host = NULL; seterr(d, "mmap BO: %s", strerror(errno)); ioctl(d->fd, DRM_IOCTL_GEM_CLOSE, &gc); return -1;
  }
  b->fd = (int)c.handle; b->size = size; b->len = len; b->va = c.dma_address;
  return 0;
}
static void accel_buf_fini(g4_dev *d, g4_buf *b) {
  munmap(b->host, b->len);
  if (d && d->fd >= 0) { struct drm_gem_close gc = { .handle = (uint32_t)b->fd }; ioctl(d->fd, DRM_IOCTL_GEM_CLOSE, &gc); }
  b->host = NULL; b->fd = -1;
}
static int64_t accel_send(g4_dev *d, uint64_t desc_va, size_t dlen, uint8_t prio, uint8_t qos, uint8_t cl, uint8_t b12, int nofence) {
  struct drm_edgetpu_submit s = { 0 }; uint8_t *c = s.command; uint64_t seq = d->seq++; uint32_t dsz = pow2(dlen);
  c[10] = prio; c[12] = b12; memcpy(c + 16, &desc_va, 8); memcpy(c + 24, &dsz, 4);
  if (nofence) memset(c + 32, 0xff, 8);
  c[44] = qos; c[45] = cl;
  const int k = (int)(seq % G4_RESP);
  if (ioctl(d->fd, DRM_IOCTL_EDGETPU_SUBMIT, &s)) { seterr(d, "SUBMIT seq %llu: %s", (unsigned long long)seq, strerror(errno)); return -1; }
  d->r_done[k] = 0; d->r_seq[k] = seq; d->r_job[k] = s.job_id;
  return (int64_t)seq;
}
static int accel_wait(g4_dev *d, uint64_t seq) {
  const int k = (int)(seq % G4_RESP);
  if (!(d->r_done[k] && d->r_seq[k] == seq)) {
    if (d->r_seq[k] != seq) { seterr(d, "VII seq %llu: no longer tracked", (unsigned long long)seq); return -1; }
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    struct drm_edgetpu_wait w = { .job_id = d->r_job[k],
                                  .timeout_ns = (int64_t)t.tv_sec * 1000000000 + t.tv_nsec + (int64_t)d->timeout_ms * 1000000 };
    int rc; while ((rc = ioctl(d->fd, DRM_IOCTL_EDGETPU_WAIT, &w)) && errno == EINTR) {}
    if (rc) { seterr(d, "VII seq %llu: WAIT: %s", (unsigned long long)seq, strerror(errno)); return -1; }
    d->r_done[k] = 1; d->r_code[k] = w.code; d->r_retval[k] = w.retval;
  }
  d->retval = d->r_retval[k];
  if (d->r_code[k]) { seterr(d, "VII seq %llu: firmware code 0x%x retval 0x%llx", (unsigned long long)seq, d->r_code[k], (unsigned long long)d->r_retval[k]); return -1; }
  return 0;
}
static int accel_open(g4_dev *d) {                    // opening the node made us a firmware client and keeps the TPU up
  for (int i = 0; i < 2; i++) if (buf_init(d, &d->scratch[i], 0x80000, 4, 0)) return -1;
  return buf_init(d, &d->desc, 4096, 0, 0xffffffffu);
}
static const struct g4_transport accel_transport = {
  .open = accel_open, .buf_init = accel_buf_init, .buf_fini = accel_buf_fini, .send = accel_send, .wait = accel_wait,
};
// Open an accel node if it belongs to the edgetpu driver, else -1 with errno ENODEV
static int accel_open_node(const char *path) {
  char drv[16] = { 0 }; struct drm_version v = { .name = drv, .name_len = sizeof drv - 1 };
  int fd = open(path, O_RDWR | O_CLOEXEC); if (fd < 0) return -1;
  if (!ioctl(fd, DRM_IOCTL_VERSION, &v) && !strcmp(drv, "edgetpu")) return fd;
  close(fd); errno = ENODEV; return -1;
}
// Nodes are numbered in probe order and other accelerators have one too, so ask each for its driver. -1 with errno ENODEV:
// there is none; with another: a node could not be opened, so it may be the one.
static int accel_find(void) {
  int err = ENODEV;
  for (int i = 0; i < 64; i++) {
    char path[32]; snprintf(path, sizeof path, "/dev/accel/accel%d", i);
    int fd = accel_open_node(path);
    if (fd >= 0) return fd;
    if (errno != ENOENT && errno != ENODEV) err = errno;
  }
  errno = err;
  return -1;
}
static int drain_old(g4_dev *d) {                    // in-flight async commands a full ring behind d->seq share its slot: wait them out
  for (int i = 0; i < d->ninfl; ) {
    if (d->inflight[i] + G4_RING <= d->seq) { uint64_t s = d->inflight[i]; d->inflight[i] = d->inflight[--d->ninfl]; if (d->tr->wait(d, s)) return -1; }
    else i++;
  }
  return 0;
}
static int vii(g4_dev *d, g4_buf *desc, size_t dlen, uint8_t prio, uint8_t qos, uint8_t cl, uint8_t b12, int nofence) {
  if (drain_old(d)) return -1;
  int64_t s = d->tr->send(d, desc->va, dlen, prio, qos, cl, b12, nofence); if (s < 0) return -1;
  return d->tr->wait(d, (uint64_t)s);
}

#ifdef __ANDROID__
#include "npu_g4_tachyon.inc"
#else
void g4_params_done(g4_dev *d, g4_buf *b) { (void)d; (void)b; }
#endif
// The mainline accel driver if this kernel has it, else the vendor one, else (no root) the Tachyon service. G4_ACCEL_NODE names
// an accel node to use instead; G4_TRANSPORT=tachyon / =direct forces / forbids the service.
static int transport_open(g4_dev *d) {
  const char *node = getenv("G4_ACCEL_NODE"), *want = getenv("G4_TRANSPORT");
#ifdef __ANDROID__
  if (want && !strcmp(want, "tachyon")) { d->tr = &tachyon_transport; return 0; }
#endif
  d->tr = &accel_transport;
  d->fd = node ? accel_open_node(node) : accel_find();
  if (d->fd >= 0) return 0;
  int err = errno;
  if (node) { seterr(d, "open %s: %s", node, strerror(err)); return -1; }
  d->tr = &vendor_transport;
  d->fd = open("/dev/edgetpu", O_RDWR | O_CLOEXEC);
  if (d->fd >= 0) return 0;
#ifdef __ANDROID__
  if (!want || strcmp(want, "direct")) { d->tr = &tachyon_transport; return 0; }
#endif
  (void)want;
  if (errno != ENOENT) seterr(d, "open /dev/edgetpu: %s (run as root)", strerror(errno));
  else if (err != ENODEV) seterr(d, "open /dev/accel/accel*: %s", strerror(err));
  else seterr(d, "no edgetpu device: neither an edgetpu node in /dev/accel nor /dev/edgetpu");
  return -1;
}

int g4_no_root(const g4_dev *d) { return d->t != NULL; }
int g4_view(g4_dev *d, const g4_buf *b, size_t off, size_t len, g4_buf *v) {
  if (!len || off > b->len || len > b->len - off) { seterr(d, "g4_view: bytes %zu..+%zu are not in a buffer of %zu", off, len, (size_t)b->len); return -1; }
#ifdef __ANDROID__
  if (d->t) return t_view(d, b, off, len, v);
#endif
  (void)d; *v = *b; v->host = (char *)b->host + off; v->va = b->va + off; v->size = v->len = len; return 0;
}
void g4_main_env(char **argv) {
#ifdef __ANDROID__
  if (getenv("G4_HELPER")) _exit(h_main(atoi(getenv("G4_HELPER"))));   // started by h_spawn
  t_main_env = 1;
  const char *lp = getenv("LD_LIBRARY_PATH"), *tr = getenv("G4_TRANSPORT"); int force = tr && !strcmp(tr, "tachyon");
  if ((tr && !force) || (!force && (!access("/dev/edgetpu", R_OK | W_OK) || !access("/dev/accel", F_OK)))) return;
  if (getenv("G4_ENV_SET") || (lp && !strncmp(lp, "/system/lib64", 13))) return;
  char path[4096]; snprintf(path, sizeof path, "/system/lib64:/vendor/lib64%s%s", lp && *lp ? ":" : "", lp ? lp : "");   // what the user had set stays, behind
  setenv("G4_ENV_SET", "1", 1); setenv("LD_LIBRARY_PATH", path, 1); execv("/proc/self/exe", argv);   // on failure go on: g4_open explains
#else
  (void)argv;
#endif
}
static void pw_user(g4_dev *d), pw_touch(const g4_dev *d), pw_leave(g4_dev *d);
static void dev_close(g4_dev *d);
static g4_dev *dev_open(int wt, int wm) {
  g4_dev *d = calloc(1, sizeof *d); if (!d) return NULL;
  d->fd = d->efd0 = d->efd1 = -1; d->scratch[0].fd = d->scratch[1].fd = d->desc.fd = -1; for (int i = 0; i < G4_RING; i++) d->ring[i].fd = -1;
  const char *to = getenv("G4_TIMEOUT_MS"); d->timeout_ms = to ? atoi(to) : 5000;
  uint8_t t[512]; size_t n;
  if (transport_open(d)) { fprintf(stderr, "libnpu_g4: %s\n", d->err); free(d); return NULL; }
  if (d->tr->open(d)) goto fail;
  if (d->t) return d;                                    // the service sets the device up
  for (int i = 0; i < 2; i++) {
    if (!(n = g4_desc_scratch(t, sizeof t, d->scratch[i].va, d->scratch[i].len))) goto fail;
    put(&d->desc, t, n); if (vii(d, &d->desc, n, 11, 0, (uint8_t)(1u << i), 0, 0)) goto fail;
  }
  if (!(n = desc_wake(t, sizeof t, wt, wm))) goto fail;
  put(&d->desc, t, n); if (vii(d, &d->desc, n, 10, 2, 0x01, 0, 0)) goto fail;
  return d;
fail:
  fprintf(stderr, "libnpu_g4: g4_open failed: %s\n", d->err);
  dev_close(d); return NULL;
}
g4_dev *g4_open(void) { levels(); g4_dev *d = dev_open(lv.wt, lv.wm); if (d) pw_user(d); return d; }
void g4_close(g4_dev *d) { if (!d) return; pw_leave(d); dev_close(d); }

// ---- full speed while there is work. A client's wake lock can be raised but not lowered again, so the lock at the top level is
// held by a second client: opened when runs start, closed after G4_IDLE_MS (500) without one. One per process. Android's vendor
// driver only: the service sets the speed per program itself.
#ifdef __ANDROID__
static struct { pthread_mutex_t mu; pthread_cond_t cv; pthread_t th; int users, stop, idle_ms; atomic_int up; _Atomic double last; } pw =
  { .mu = PTHREAD_MUTEX_INITIALIZER, .cv = PTHREAD_COND_INITIALIZER };
static void *pw_main(void *a) {
  (void)a; pthread_mutex_lock(&pw.mu);
  while (!pw.stop) {
    if (!atomic_load(&pw.up)) { pthread_cond_wait(&pw.cv, &pw.mu); continue; }
    pthread_mutex_unlock(&pw.mu); g4_dev *h = dev_open(6, 6); pthread_mutex_lock(&pw.mu);
    for (double left; !pw.stop && (left = pw.idle_ms - (g4_now_ms() - atomic_load(&pw.last))) > 0;) {
      struct timespec t; clock_gettime(CLOCK_REALTIME, &t); long ns = t.tv_nsec + (long)(fmod(left, 1000) * 1e6) + 1000000;
      t.tv_sec += (time_t)(left / 1000) + ns / 1000000000; t.tv_nsec = ns % 1000000000; pthread_cond_timedwait(&pw.cv, &pw.mu, &t);
    }
    atomic_store(&pw.up, 0); pthread_mutex_unlock(&pw.mu);
    dev_close(h); dev_close(dev_open(G4_DEF_WL_TPU, G4_DEF_WL_MEM));   // the clocks only go down when some client asks for a lower lock
    pthread_mutex_lock(&pw.mu);
  }
  pthread_mutex_unlock(&pw.mu); return NULL;
}
static void pw_user(g4_dev *d) {
  if (d->tr != &vendor_transport || lv.fixed || lv.ps != 6) return;
  const char *e = getenv("G4_IDLE_MS"); pthread_mutex_lock(&pw.mu); pw.idle_ms = e && *e ? atoi(e) : 500;
  if (!pw.users) { pw.stop = 0; atomic_store(&pw.up, 0); if (pthread_create(&pw.th, NULL, pw_main, NULL)) { pthread_mutex_unlock(&pw.mu); return; } }
  pw.users++; d->pw = 1; pthread_mutex_unlock(&pw.mu);
}
static void pw_touch(const g4_dev *d) {   // a run starts or ends
  if (!d->pw) return;
  atomic_store_explicit(&pw.last, g4_now_ms(), memory_order_relaxed);
  if (!atomic_load_explicit(&pw.up, memory_order_relaxed)) { pthread_mutex_lock(&pw.mu); atomic_store(&pw.up, 1); pthread_cond_signal(&pw.cv); pthread_mutex_unlock(&pw.mu); }
}
static void pw_leave(g4_dev *d) {
  if (!d->pw) return;
  d->pw = 0; pthread_mutex_lock(&pw.mu); int last = --pw.users == 0; if (last) { pw.stop = 1; pthread_cond_signal(&pw.cv); } pthread_mutex_unlock(&pw.mu);
  if (last) pthread_join(pw.th, NULL);
}
// ---- the clock, for benchmarks: average over the time between start and stop, NPU off not counted
static struct { pthread_t th; atomic_int on; double sum; long n, max; } ck;
static long ck_read(const char *f) { char p[96]; snprintf(p, sizeof p, "/sys/class/devfreq/1a000000.rio/%s", f); FILE *h = fopen(p, "r"); long v = -1; if (h) { if (fscanf(h, "%ld", &v) != 1) v = -1; fclose(h); } return v; }
static void *ck_main(void *a) { (void)a; while (atomic_load(&ck.on)) { long v = ck_read("cur_freq"); if (v > 0) { ck.sum += (double)v; ck.n++; } usleep(5000); } return NULL; }
int g4_clock_mhz(void) { long v = ck_read("cur_freq"); return v < 0 ? -1 : (int)(v / 1000000); }
void g4_clock_start(void) {
  if (atomic_load(&ck.on)) return;
  ck.sum = 0; ck.n = 0; ck.max = ck_read("max_freq"); atomic_store(&ck.on, 1); if (pthread_create(&ck.th, NULL, ck_main, NULL)) atomic_store(&ck.on, 0);
}
const char *g4_clock_stop(void) {
  static char s[64]; if (atomic_load(&ck.on)) { atomic_store(&ck.on, 0); pthread_join(ck.th, NULL); }
  if (ck.n && ck.max > 0) snprintf(s, sizeof s, "NPU at %.0f of %ld MHz", ck.sum / (double)ck.n / 1e6, ck.max / 1000000);
  else snprintf(s, sizeof s, "NPU clock not readable");
  return s;
}
#else
static void pw_user(g4_dev *d) { (void)d; }
static void pw_touch(const g4_dev *d) { (void)d; }
static void pw_leave(g4_dev *d) { (void)d; }
void g4_clock_start(void) {}
int g4_clock_mhz(void) { return -1; }
const char *g4_clock_stop(void) { return "NPU clock not readable"; }
#endif
static void dev_close(g4_dev *d) {
  if (!d) return;
  for (int i = 0; i < d->nring; i++) buf_fini(d, &d->ring[i]);
  buf_fini(d, &d->desc); buf_fini(d, &d->scratch[0]); buf_fini(d, &d->scratch[1]);
#ifdef __ANDROID__
  if (d->t) t_close(d);
#endif
  if (d->efd0 >= 0) close(d->efd0);
  if (d->efd1 >= 0) close(d->efd1);
  if (d->fd >= 0) close(d->fd);
  free(d);
}
g4_buf *g4_alloc(g4_dev *d, size_t size) {
  g4_buf *b = malloc(sizeof *b); if (!b) return NULL;
  if (buf_init(d, b, size, 0xc, 0x101)) { free(b); return NULL; }
  return b;
}
// I/O buffer from the uncached system heap: CPU writes go straight to memory (write-combined), so no cache maintenance is
// needed before the NPU reads it. For data the CPU only writes (KV caches); CPU reads from it are slow.
g4_buf *g4_alloc_uncached(g4_dev *d, size_t size) {
  g4_buf *b = malloc(sizeof *b); if (!b) return NULL;
  if (d->tr->buf_init(d, b, size, 0xc, 0x101, 1)) { free(b); return NULL; }
  return b;
}
void g4_buf_free(g4_dev *d, g4_buf *b) { if (!b) return; buf_fini(d, b); free(b); }

g4_model *g4_load(g4_dev *d, const void *dgc, size_t n) {
  g4_model *m = calloc(1, sizeof *m); if (!m) return NULL;
  m->dgc.fd = m->desc.fd = -1; for (int i = 0; i < G4_MAX_SEG; i++) m->scr[i].fd = -1;
  char e[200];
  if (g4_parse(dgc, n, &m->info, e, sizeof e)) { seterr(d, "parse: %s", e); free(m); return NULL; }
  const g4_info *I = &m->info; size_t sz = n - I->wrapper;
#ifdef __ANDROID__
  if (d->t && d->t->sock >= 0) { if (h_load(d, m, dgc, n)) { free(m); return NULL; } return m; }
  if (d->t) { if (t_load_file_image(d, m, dgc, n, NULL, 0)) { t_unload(d, m); free(m); return NULL; } return m; }
#endif
  if (I->steps > 1) { seterr(d, "this file holds %d NPU programs with helper steps between them: only Google's service runs those (G4_TRANSPORT=tachyon)", I->steps); free(m); return NULL; }
  if (buf_init(d, &m->dgc, sz, 0, 0xffffffffu) || buf_init(d, &m->desc, 65536, 0, 0xffffffffu)) goto fail;
  put(&m->dgc, (const uint8_t *)dgc + I->wrapper, sz);
  g4_segva sv[G4_MAX_SEG];
  for (int i = 0; i < I->nseg; i++) {
    sv[i].index = I->seg[i].index; sv[i].size = I->seg[i].size;
    if (I->seg[i].scratch) { if (buf_init(d, &m->scr[i], I->seg[i].size, 8, 0xffffffffu)) goto fail; sv[i].va = m->scr[i].va; }
    else sv[i].va = m->dgc.va + I->seg[i].off;
  }
  static _Thread_local uint8_t t[65536]; size_t dl = g4_desc_load(t, sizeof t, m->dgc.va + I->exec_off, I->exec_size, sv, I->nseg);
  if (!dl) { seterr(d, "load descriptor overflow"); goto fail; }
  put(&m->desc, t, dl);
  if (vii(d, &m->desc, dl, 11, 0, (uint8_t)(1u << (I->cluster & 7)), 0, 0)) goto fail;
  m->token = d->retval;
  return m;
fail:
  for (int i = 0; i < G4_MAX_SEG; i++) buf_fini(d, &m->scr[i]);
  buf_fini(d, &m->desc); buf_fini(d, &m->dgc); free(m); return NULL;
}
g4_buf *g4_alloc_param(g4_dev *d, size_t size) {          // params buffer, mapped like program memory (flags 0, all dies)
  g4_buf *b = calloc(1, sizeof *b); if (!b) return NULL;
  if (buf_init(d, b, size, 0, 0xffffffffu)) { free(b); return NULL; }
  return b;
}
// A graph sharing `base`'s mapped program + scratch, whose params segment is read from `params` (no copy, no allocation:
// one VII load through the device descriptor buffer). The firmware holds ~158 graphs per client: unload views after use.
g4_model *g4_load_view(g4_dev *d, const g4_model *base, const g4_buf *params) {
  if (!base || !params) { seterr(d, "load_view: null"); return NULL; }
#ifdef __ANDROID__
  if (d->t && d->t->sock >= 0) { g4_model *v; int64_t s = h_view(d, base, params, &v); if (s < 0) return NULL; if (h_wait(d, (uint64_t)s)) { free(v); return NULL; } return v; }
#endif
  if (d->t) { seterr(d, "load_view: without root only on the second and later clients"); return NULL; }
  g4_model *m = calloc(1, sizeof *m); if (!m) return NULL;
  m->info = base->info; m->view = 1; m->dgc = base->dgc; m->desc = d->desc;
  for (int i = 0; i < G4_MAX_SEG; i++) m->scr[i] = base->scr[i];
  const g4_info *I = &m->info; g4_segva sv[G4_MAX_SEG]; int np = 0;
  for (int i = 0; i < I->nseg; i++) {
    sv[i].index = I->seg[i].index; sv[i].size = I->seg[i].size;
    if (I->seg[i].scratch) sv[i].va = base->scr[i].va;
    else if (strstr(I->seg[i].name, "params")) {
      if (params->len < I->seg[i].size) { seterr(d, "load_view: params buffer %zu B < segment %llu B", params->len, (unsigned long long)I->seg[i].size); free(m); return NULL; }
      sv[i].va = params->va; np++;
    } else sv[i].va = base->dgc.va + I->seg[i].off;
  }
  if (np != 1) { seterr(d, "load_view: %d params segments (need 1)", np); free(m); return NULL; }
  uint8_t t[2048]; size_t dl = g4_desc_load(t, sizeof t, base->dgc.va + I->exec_off, I->exec_size, sv, I->nseg);
  if (!dl) { seterr(d, "load descriptor overflow"); free(m); return NULL; }
  put(&m->desc, t, dl);
  if (vii(d, &m->desc, dl, 11, 0, (uint8_t)(1u << (I->cluster & 7)), 0, 0)) { free(m); return NULL; }
  m->token = d->retval; return m;
}
g4_model *g4_load_file(g4_dev *d, const char *path) {
  int fd = open(path, O_RDONLY | O_CLOEXEC); if (fd < 0) { seterr(d, "%s: %s", path, strerror(errno)); return NULL; }
  struct stat st; if (fstat(fd, &st)) { close(fd); return NULL; }
  void *p = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0); close(fd);
  if (p == MAP_FAILED) { seterr(d, "mmap %s: %s", path, strerror(errno)); return NULL; }
  g4_model *m = g4_load(d, p, (size_t)st.st_size); munmap(p, (size_t)st.st_size); return m;
}
g4_model *g4_load_ext(g4_dev *d, const void *dgc, size_t n, const uint64_t *ext_va, int n_ext) {
  g4_model *m = calloc(1, sizeof *m); if (!m) return NULL;
  m->dgc.fd = m->desc.fd = -1; for (int i = 0; i < G4_MAX_SEG; i++) m->scr[i].fd = -1;
  char e[200];
  if (g4_parse_ext(dgc, n, &m->info, e, sizeof e)) { seterr(d, "parse: %s", e); free(m); return NULL; }
  const g4_info *I = &m->info; size_t sz = n - I->wrapper; int k = 0;
  if (I->steps > 1 && !d->t) { seterr(d, "this file holds %d NPU programs with helper steps between them: only Google's service runs those (G4_TRANSPORT=tachyon)", I->steps); free(m); return NULL; }
#ifdef __ANDROID__
  if (d->t && d->t->sock >= 0) { seterr(d, "load_ext: only on the first client"); free(m); return NULL; }
  if (d->t) { if (t_load_file_image(d, m, dgc, n, ext_va, n_ext)) { t_unload(d, m); free(m); return NULL; } return m; }
#endif
  if (buf_init(d, &m->dgc, sz, 0, 0xffffffffu) || buf_init(d, &m->desc, 65536, 0, 0xffffffffu)) goto fail;
  put(&m->dgc, (const uint8_t *)dgc + I->wrapper, sz);
  static g4_segva sv[G4_MAX_SEG];
  for (int i = 0; i < I->nseg; i++) {
    sv[i].index = I->seg[i].index; sv[i].size = I->seg[i].size;
    if (I->seg[i].scratch) { if (buf_init(d, &m->scr[i], I->seg[i].size, 8, 0xffffffffu)) goto fail; sv[i].va = m->scr[i].va; }
    else if (I->seg[i].external) {
      if (k >= n_ext) { seterr(d, "load_ext: %d external segments given, more needed", n_ext); goto fail; }
      sv[i].va = ext_va[k++];
    } else sv[i].va = m->dgc.va + I->seg[i].off;
  }
  if (k != n_ext) { seterr(d, "load_ext: %d external segments given, %d used", n_ext, k); goto fail; }
  static uint8_t t[65536]; size_t dl = g4_desc_load(t, sizeof t, m->dgc.va + I->exec_off, I->exec_size, sv, I->nseg);
  if (!dl) { seterr(d, "load descriptor overflow"); goto fail; }
  put(&m->desc, t, dl);
  if (vii(d, &m->desc, dl, 11, 0, (uint8_t)(1u << (I->cluster & 7)), 0, 0)) goto fail;
  m->token = d->retval;
  return m;
fail:
  for (int i = 0; i < G4_MAX_SEG; i++) buf_fini(d, &m->scr[i]);
  buf_fini(d, &m->desc); buf_fini(d, &m->dgc); free(m); return NULL;
}
const g4_info *g4_model_info(const g4_model *m) { return &m->info; }
uint64_t g4_model_token(const g4_model *m) { return m->token; }
void g4_unload(g4_dev *d, g4_model *m) {   // firmware unregister (frees one of the ~158 graph slots), then our buffers
  if (!m) return;
#ifdef __ANDROID__
  if (d->t && d->t->sock >= 0) { h_msg q = { .op = H_UNLOAD, .a = m->rid }; h_say(d, &q, -1); free(m); return; }
  if (d->t) { t_unload(d, m); free(m); return; }
#endif
  if (m->token && m->desc.host) {
    uint8_t t[256]; size_t dl = g4_desc_unload(t, sizeof t, m->token);
    if (dl) { put(&m->desc, t, dl); if (vii(d, &m->desc, dl, 11, 0, (uint8_t)(1u << (m->info.cluster & 7)), 0, 0)) { /* error kept in d->err */ } }
  }
  if (m->view) { free(m); return; }
  for (int i = 0; i < G4_MAX_SEG; i++) buf_fini(d, &m->scr[i]);
  buf_fini(d, &m->desc); buf_fini(d, &m->dgc); free(m);
}

int g4_run(g4_dev *d, g4_model *m, g4_buf **in, g4_buf **out) {
  const g4_info *I = &m->info; g4_iova iv[G4_MAX_IO], ov[G4_MAX_IO];
  for (int i = 0; i < I->nin; i++) {
    if (!in[i] || in[i]->len < I->in[i].size) { seterr(d, "input %d (%s) needs %u B", i, I->in[i].name, I->in[i].size); return -1; }
    iv[i].va = in[i]->va; iv[i].size = (in[i]->size + 63) & ~(uint64_t)63;
  }
  for (int i = 0; i < I->nout; i++) {
    if (!out[i] || out[i]->len < I->out[i].size) { seterr(d, "output %d (%s) needs %u B", i, I->out[i].name, I->out[i].size); return -1; }
    ov[i].va = out[i]->va; ov[i].size = (out[i]->size + 63) & ~(uint64_t)63;
  }
#ifdef __ANDROID__
  if (d->t) { int64_t s = t_submit(d, m, in, out, 0); return s < 0 ? -1 : t_wait(d, (uint64_t)s); }
#endif
  uint8_t t[4096]; size_t dl = g4_desc_exec(t, sizeof t, m->token, iv, I->nin, ov, I->nout);
  if (!dl) { seterr(d, "exec descriptor overflow"); return -1; }
  put(&m->desc, t, dl);
  uint8_t cl = (uint8_t)(0x80 | (1u << (I->cluster & 7)));
  uint8_t qos = I->cluster < 2 ? 1 : 0;   // observed: 1 for cluster 0 models, 0 for a cluster-2 model (heuristic)
  if (getenv("G4_QOS")) qos = (uint8_t)atoi(getenv("G4_QOS"));   // Google's Gemma runtime: 1 on cluster 2
  pw_touch(d); int rc = vii(d, &m->desc, dl, 11, qos, cl, 0x40, 1); pw_touch(d); return rc;
}

// ---- async submission. The firmware runs one client's commands in order, so a chain of dependent runs (B reads A's output
// buffer) can be queued without waiting; wait for the last one (or each one whose output the CPU needs).
static g4_buf *ring_slot(g4_dev *d, uint64_t seq) {
  const int k = (int)(seq % G4_RING);
  if (k >= d->nring) {                                   // lazily map descriptor buffers up to slot k
    for (int i = d->nring; i <= k; i++) if (buf_init(d, &d->ring[i], 4096, 0, 0xffffffffu)) return NULL;
    d->nring = k + 1;
  }
  return &d->ring[k];
}
static int64_t submit_desc(g4_dev *d, const uint8_t *t, size_t dl, uint8_t prio, uint8_t qos, uint8_t cl, uint8_t b12, int nofence) {
  if (drain_old(d)) return -1;          // the slot for this seq must not hold a command still in flight
  g4_buf *b = ring_slot(d, d->seq); if (!b) return -1;
  put(b, t, dl);
  int64_t s = d->tr->send(d, b->va, dl, prio, qos, cl, b12, nofence); if (s < 0) return -1;
  if (d->ninfl < G4_RING) d->inflight[d->ninfl++] = (uint64_t)s;
  return s;
}
int64_t g4_submit_run(g4_dev *d, g4_model *m, g4_buf **in, g4_buf **out) {
  const g4_info *I = &m->info; g4_iova iv[G4_MAX_IO], ov[G4_MAX_IO];
  for (int i = 0; i < I->nin; i++) {
    if (!in[i] || in[i]->len < I->in[i].size) { seterr(d, "input %d (%s) needs %u B", i, I->in[i].name, I->in[i].size); return -1; }
    iv[i].va = in[i]->va; iv[i].size = (in[i]->size + 63) & ~(uint64_t)63;
  }
  for (int i = 0; i < I->nout; i++) {
    if (!out[i] || out[i]->len < I->out[i].size) { seterr(d, "output %d (%s) needs %u B", i, I->out[i].name, I->out[i].size); return -1; }
    ov[i].va = out[i]->va; ov[i].size = (out[i]->size + 63) & ~(uint64_t)63;
  }
#ifdef __ANDROID__
  if (d->t) return t_submit(d, m, in, out, 0);
#endif
  uint8_t t[4096]; size_t dl = g4_desc_exec(t, sizeof t, m->token, iv, I->nin, ov, I->nout);
  if (!dl) { seterr(d, "exec descriptor overflow"); return -1; }
  uint8_t cl = (uint8_t)(0x80 | (1u << (I->cluster & 7))), qos = I->cluster < 2 ? 1 : 0;
  pw_touch(d); return submit_desc(d, t, dl, 11, qos, cl, 0x40, 1);
}
int64_t g4_submit_load_view(g4_dev *d, const g4_model *base, const g4_buf *params, g4_model **out) {
  *out = NULL; if (!base || !params) { seterr(d, "load_view: null"); return -1; }
#ifdef __ANDROID__
  if (d->t && d->t->sock >= 0) return h_view(d, base, params, out);
#endif
  if (d->t) { seterr(d, "load_view: without root only on the second and later clients"); return -1; }
  g4_model *m = calloc(1, sizeof *m); if (!m) return -1;
  m->info = base->info; m->view = 1; m->dgc = base->dgc; m->desc = d->desc;
  for (int i = 0; i < G4_MAX_SEG; i++) m->scr[i] = base->scr[i];
  const g4_info *I = &m->info; g4_segva sv[G4_MAX_SEG]; int np = 0;
  for (int i = 0; i < I->nseg; i++) {
    sv[i].index = I->seg[i].index; sv[i].size = I->seg[i].size;
    if (I->seg[i].scratch) sv[i].va = base->scr[i].va;
    else if (strstr(I->seg[i].name, "params")) { if (params->len < I->seg[i].size) { seterr(d, "load_view: params too small"); free(m); return -1; } sv[i].va = params->va; np++; }
    else sv[i].va = base->dgc.va + I->seg[i].off;
  }
  if (np != 1) { seterr(d, "load_view: %d params segments (need 1)", np); free(m); return -1; }
  uint8_t t[2048]; size_t dl = g4_desc_load(t, sizeof t, base->dgc.va + I->exec_off, I->exec_size, sv, I->nseg);
  if (!dl) { seterr(d, "load descriptor overflow"); free(m); return -1; }
  int64_t s = submit_desc(d, t, dl, 11, 0, (uint8_t)(1u << (I->cluster & 7)), 0, 0); if (s < 0) { free(m); return -1; }
  *out = m; return s;                                    // token known after g4_wait(s): call g4_view_token(d, m, s)
}
int g4_wait(g4_dev *d, int64_t seq) {
  if (seq < 0) return -1;
  for (int i = 0; i < d->ninfl; i++) if (d->inflight[i] == (uint64_t)seq) { d->inflight[i] = d->inflight[--d->ninfl]; break; }
  int rc = d->tr->wait(d, (uint64_t)seq); pw_touch(d); return rc;
}
int g4_finish_load(g4_dev *d, g4_model *m, int64_t seq) { if (g4_wait(d, seq)) return -1; m->token = d->retval; return 0; }
int64_t g4_submit_unload(g4_dev *d, g4_model *m) {    // views only (no buffers to free); frees m
  if (!m || !m->view) { seterr(d, "submit_unload: views only"); return -1; }
  if (d->t) { g4_unload(d, m); return 0; }
  uint8_t t[256]; size_t dl = g4_desc_unload(t, sizeof t, m->token); uint8_t cl = (uint8_t)(1u << (m->info.cluster & 7)); free(m);
  if (!dl) return -1;
  return submit_desc(d, t, dl, 11, 0, cl, 0, 0);
}
int g4_wait_all(g4_dev *d) {
  int rc = 0;
#ifdef __ANDROID__
  while (d->t && d->t->nfly) if (t_wait_lane(d, d->t->fly[0])) rc = -1;
#endif
  while (d->ninfl) { uint64_t s = d->inflight[--d->ninfl]; if (d->tr->wait(d, s)) rc = -1; } return rc; }
long g4_busy_count(const g4_dev *d) { return d->n_busy; }
