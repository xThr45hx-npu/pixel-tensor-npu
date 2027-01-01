// npu_g6_tachyon.inc — included by npu_g6.c (one translation unit, so tools that compile npu_g6.c alone keep working).
// The Tachyon transport: libnpu_g6 over Google's Tachyon compute service, through the SouthBound API (thr*) of the public vendor
// library libedgetpu_litert.so. For a plain app uid with SELinux enforcing: no root, no device node access, no allowlist.
// G6_TRANSPORT=tachyon forces it, =direct forbids it; unset = direct first, Tachyon if the direct path cannot open the device.
// Programs (desc.bin + p0/p1/p2 dirs, unchanged) are wrapped into the compiled-model container the service loads, built here
// (same layout as Google's compiler output: one subgraph per program, an edgetpu-custom-op-2 op holding the desc, the params as
// darwinn_external_parameter_K tensors, I/O tensors named after the desc's I/O ports). The service COPIES the params when a
// container loads, so every program bound to one weight buffer goes into one container (one signature each, sharing the p1
// tensor buffer = one copy); containers load lazily at the first call of any of their programs (or g6_release_host).
// Buffers are dma-bufs registered with the service (offset windows for g6_view). Each graph keeps a few invocation contexts
// keyed by the attached buffers, so steady-state calls re-attach nothing. Measured: ~0.6-0.8 ms per call (direct + wake lock:
// ~0.2 ms; the difference is the service round trip, not NPU time: 0.14 ms hardware per tile call either way).
// Needs /system/lib64 ahead of /vendor/lib64 in LD_LIBRARY_PATH (vendor first: the client cannot reach the service and aborts).
#include <linux/dma-buf.h>
#include <stdbool.h>
#define G6C_MAXPROG 8
typedef struct { char name[64]; int dtype, ndim; int shape[8]; size_t bytes; } g6c_port;   // dtype: 7 f32, 1 int8, 2 packed 4-bit
typedef struct { const void *desc; size_t ndesc; const g6c_port *in, *out; int nin, nout; const void *par[8]; size_t plen[8]; int np; const char *sig; } g6c_prog;
// ---- desc (DGC0 -> DWS0 -> graph 0) reader
static uint32_t U32(const uint8_t *b, size_t o) { uint32_t v; memcpy(&v, b + o, 4); return v; }
static int32_t I32(const uint8_t *b, size_t o) { int32_t v; memcpy(&v, b + o, 4); return v; }
static uint16_t U16(const uint8_t *b, size_t o) { uint16_t v; memcpy(&v, b + o, 2); return v; }
typedef struct { const uint8_t *b; size_t n; } fb;
static int slot(fb f, size_t t, int i, size_t *at) {          // field i of the table at t: 1 + its absolute position, 0 if absent
  if (t + 4 > f.n) return 0;
  int64_t vt = (int64_t)t - I32(f.b, t); if (vt < 0 || (size_t)vt + 4 > f.n) return 0;
  uint16_t vs = U16(f.b, vt); size_t p = 4 + 2 * (size_t)i; if (p + 2 > vs) return 0;
  if ((size_t)vt + p + 2 > f.n) return 0; uint16_t o = U16(f.b, vt + p); if (!o || t + o + 4 > f.n) return 0;
  *at = t + o; return 1;
}
static int ref(fb f, size_t t, int i, size_t *to) {            // uoffset field -> target position
  size_t a; if (!slot(f, t, i, &a)) return 0; size_t r = a + U32(f.b, a); if (r + 4 > f.n) return 0; *to = r; return 1;
}
static int vec(fb f, size_t t, int i, size_t es, size_t *data, uint32_t *len) {   // es: bytes per element; the whole vector lies inside the file
  size_t v; if (!ref(f, t, i, &v)) return 0; *len = U32(f.b, v); *data = v + 4; return *data <= f.n && *len <= (f.n - *data) / es;
}
static size_t elem_tab(fb f, size_t data, uint32_t k) { size_t e = data + 4 * (size_t)k; return e + U32(f.b, e); }
static int dtype_bytes(int dt) { return dt == 7 || dt == 4 ? 4 : dt == 1 || dt == 2 ? 1 : 0; }   // 7 f32, 4 int32 (e.g. ARG_MAX), 1 int8, 2 packed 4-bit (bytes in shape)

static int read_port(fb w, size_t g_ports, uint32_t np, uint32_t idx, g6c_port *p) {
  if (idx >= np) return -1;
  size_t pt = elem_tab(w, g_ports, idx), a, d; uint32_t n;
  memset(p, 0, sizeof *p);
  if (vec(w, pt, 2, 1, &d, &n) && n < sizeof p->name) memcpy(p->name, w.b + d, n);
  p->dtype = slot(w, pt, 1, &a) ? w.b[a] : 0;
  size_t bytes = (size_t)dtype_bytes(p->dtype);
  if (!bytes) { fprintf(stderr, "[g6c] port %s: unknown dtype %d\n", p->name, p->dtype); return -1; }
  if (vec(w, pt, 0, 4, &d, &n)) {
    if (n > 8) return -1;
    p->ndim = (int)n; for (uint32_t k = 0; k < n; ++k) { p->shape[k] = I32(w.b, d + 4 * k); if (p->shape[k] < 0) return -1; bytes *= (size_t)p->shape[k]; }
  }
  p->bytes = bytes; return 0;
}
static int g6c_desc_io(const void *desc, size_t n, g6c_port *in, int *nin, g6c_port *out, int *nout, int maxio) {
  fb f = { desc, n }; if (n < 16 || memcmp(f.b + 4, "DGC0", 4)) return -1;
  size_t root = U32(f.b, 0), d; uint32_t len;
  if (!vec(f, root, 0, 1, &d, &len)) return -1;
  fb w = { f.b + d, len }; if (len < 8 || memcmp(w.b + 4, "DWS0", 4)) return -1;
  size_t wr = U32(w.b, 0), gd, pd, id; uint32_t ng, np, ni;
  if (!vec(w, wr, 3, 4, &gd, &ng) || !ng) return -1;
  size_t g = elem_tab(w, gd, 0);
  if (!vec(w, g, 0, 4, &pd, &np)) return -1;
  for (int io = 0; io < 2; ++io) {
    g6c_port *ps = io ? out : in; int *cnt = io ? nout : nin; *cnt = 0;
    if (!vec(w, g, 1 + io, 4, &id, &ni)) continue;
    if (ni > (uint32_t)maxio) return -1;
    for (uint32_t k = 0; k < ni; ++k) {
      size_t e = elem_tab(w, id, k), a; uint32_t pi = slot(w, e, 0, &a) ? U32(w.b, a) : 0;
      if (read_port(w, pd, np, pi, &ps[k])) return -1;
    }
    *cnt = (int)ni;
  }
  return 0;
}

// ---- forward flatbuffer writer (parents before children, so every uoffset points forward)
typedef struct { uint8_t *b; size_t n; } W;                     // b == NULL: size pass
static void wput(W *w, size_t at, const void *s, size_t k) { if (w->b) memcpy(w->b + at, s, k); }
static size_t wpad(W *w, size_t a) { while (w->n % a) { if (w->b) w->b[w->n] = 0; ++w->n; } return w->n; }
static size_t wraw(W *w, const void *s, size_t k) { size_t at = w->n; if (w->b) { if (s) memcpy(w->b + at, s, k); else memset(w->b + at, 0, k); } w->n += k; return at; }
static void w32(W *w, size_t at, uint32_t v) { wput(w, at, &v, 4); }
static void wref(W *w, size_t field, size_t target) { w32(w, field, (uint32_t)(target - field)); }
// table with nf fields of the given sizes (0 = absent); returns field positions in fp[]
static size_t wtable(W *w, int nf, const int *sz, size_t *fp) {
  uint16_t vt[2 + 16]; int al = 4; for (int i = 0; i < nf; ++i) if (sz[i] > al) al = sz[i];
  size_t off = 4;
  for (int i = 0; i < nf; ++i) { if (!sz[i]) { vt[2 + i] = 0; continue; } off = (off + sz[i] - 1) / sz[i] * sz[i]; vt[2 + i] = (uint16_t)off; off += sz[i]; }
  off = (off + 3) & ~(size_t)3;
  vt[0] = (uint16_t)(4 + 2 * nf); vt[1] = (uint16_t)off;
  wpad(w, 2); size_t vpos = wraw(w, vt, 4 + 2 * (size_t)nf);
  wpad(w, (size_t)al); size_t t = wraw(w, NULL, off);
  int32_t so = (int32_t)(t - vpos); wput(w, t, &so, 4);
  for (int i = 0; i < nf; ++i) fp[i] = sz[i] ? t + vt[2 + i] : 0;
  return t;
}
static size_t wstr(W *w, const char *s) { size_t k = strlen(s); wpad(w, 4); size_t at = w->n; uint32_t l = (uint32_t)k; wraw(w, &l, 4); wraw(w, s, k + 1); return at; }
static size_t wivec(W *w, const int32_t *v, int k) { wpad(w, 4); size_t at = w->n; uint32_t l = (uint32_t)k; wraw(w, &l, 4); wraw(w, v, 4 * (size_t)k); return at; }
static size_t wtvec(W *w, int k, size_t *elem) {             // vector of k table offsets; elem[i] = slot positions to patch
  wpad(w, 4); size_t at = w->n; uint32_t l = (uint32_t)k; wraw(w, &l, 4); for (int i = 0; i < k; ++i) elem[i] = wraw(w, NULL, 4); return at;
}
static size_t wbvec_open(W *w, size_t len, size_t align) {     // byte vector whose data starts aligned; returns data position
  while ((w->n + 4) % align) { if (w->b) w->b[w->n] = 0; ++w->n; }
  uint32_t l = (uint32_t)len; size_t at = wraw(w, &l, 4); (void)at; return w->n;
}

static const uint8_t HDR248[248] = {                           // darwinn_external_parameter header (u64 payload length follows)
  [0] = 0xd4, [206] = 0x06, [208] = 0x08, [210] = 0x04, [212] = 0x06, [216] = 0x04, [220] = 0x01, [224] = 0x0c, [230] = 0x06,
  [232] = 0x0c, [234] = 0x04, [236] = 0x06, [240] = 0x08 };
static const uint8_t CO64[64] = {                              // custom-options header before the desc; u32 at +60 = desc length
  [0] = 0x18, [18] = 0x06, [20] = 0x08, [22] = 0x04, [24] = 0x06, [28] = 0x04, [32] = 0x01, [36] = 0x0c, [40] = 0x08, [42] = 0x0c,
  [44] = 0x04, [46] = 0x08, [48] = 0x08, [52] = 0x1a, [56] = 0x04, [61] = 0x20 };

static int tfl_type(const g6c_port *p) { return p->dtype == 7 ? 0 /* FLOAT32 */ : p->dtype == 1 ? 9 /* INT8 */ : 3 /* UINT8 */; }

// Builds a container of nprog programs into dst (NULL: returns the size only). Program k = subgraph k (custom op = its desc,
// tensors = its inputs, its params, its outputs). All programs share ONE param-1 buffer (the weights; p1/p1len, may be empty);
// their other params are their own. nprog > 1 adds a SignatureDef per program (key = sig, used as the SouthBound function name).
// With p1_tail = 1 the p1 payload is written last, at an offset rounded up to head_align (*p1_payload_off); p1 may then be NULL
// (the caller places the payload there itself).
static size_t g6c_build(void *dst, const g6c_prog *pr, int nprog, const void *p1, size_t p1len, int p1_tail, size_t head_align,
                 size_t *p1_payload_off) {
  W w0 = { dst, 0 }, *w = &w0; size_t fp[16], e[G6C_MAXPROG];
  if (nprog < 1 || nprog > G6C_MAXPROG) return 0;
  int tb[G6C_MAXPROG], nb = 1;                                  // buffers: 0 empty, then per program one per tensor (its p1 tensor
  for (int k = 0; k < nprog; ++k) { tb[k] = nb; nb += pr[k].nin + pr[k].np + pr[k].nout; }   // points at the shared one), shared p1,
  const int b_p1 = nb++, b_meta = nb++;                         // metadata
  wraw(w, NULL, 4); wraw(w, "TFL3", 4);
  // Model: 0 version, 1 operator_codes, 2 subgraphs, 3 description, 4 buffers, 5 metadata_buffer, 6 metadata, 7 signature_defs
  int msz[8] = { 4, 4, 4, 4, 4, 0, 4, nprog > 1 ? 4 : 0 }; size_t model = wtable(w, 8, msz, fp); w32(w, 0, (uint32_t)model);
  size_t m_ver = fp[0], m_oc = fp[1], m_sg = fp[2], m_desc = fp[3], m_buf = fp[4], m_meta = fp[6], m_sig = fp[7];
  w32(w, m_ver, 3);
  wref(w, m_oc, wtvec(w, 1, e));                                // operator_codes [1]
  int osz[4] = { 1, 4, 4, 4 }; size_t oc = wtable(w, 4, osz, fp); wref(w, e[0], oc);
  { uint8_t c = 32; wput(w, fp[0], &c, 1); } w32(w, fp[2], 1); w32(w, fp[3], 32);
  wref(w, fp[1], wstr(w, "edgetpu-custom-op-2"));
  size_t sge[G6C_MAXPROG]; wref(w, m_sg, wtvec(w, nprog, sge));
  for (int k = 0; k < nprog; ++k) {
    const g6c_prog *P = &pr[k]; const int nin = P->nin, np = P->np, nout = P->nout, nt = nin + np + nout;
    if (nt > 60) return 0;
    int ssz[5] = { 4, 4, 4, 4, 4 }; size_t sg = wtable(w, 5, ssz, fp); wref(w, sge[k], sg);
    size_t s_t = fp[0], s_in = fp[1], s_out = fp[2], s_op = fp[3], s_name = fp[4];
    size_t te[64]; wref(w, s_t, wtvec(w, nt, te));
    for (int i = 0; i < nt; ++i) {                              // tensors: inputs, params, outputs
      const g6c_port *p = i < nin ? &P->in[i] : i >= nin + np ? &P->out[i - nin - np] : NULL;
      const int pk = i - nin;
      int tsz[4] = { 4, 1, 4, 4 }; size_t t = wtable(w, 4, tsz, fp); wref(w, te[i], t);
      uint8_t ty = p ? (uint8_t)tfl_type(p) : 3; wput(w, fp[1], &ty, 1);
      w32(w, fp[2], (uint32_t)(!p && pk == 1 ? b_p1 : tb[k] + i));
      char nm[80]; int32_t sh[8]; int nd;
      if (p) { snprintf(nm, sizeof nm, "%s", p->name); nd = p->ndim; for (int d = 0; d < nd; ++d) sh[d] = p->shape[d]; }
      else { size_t l = pk == 1 ? p1len : P->plen[pk]; snprintf(nm, sizeof nm, "darwinn_external_parameter_%d", pk); nd = 1; sh[0] = (int32_t)((l + 256 + 255) & ~(size_t)255); }
      wref(w, fp[0], wivec(w, sh, nd)); wref(w, fp[3], wstr(w, nm));
    }
    int32_t iv[64];
    for (int i = 0; i < nin; ++i) iv[i] = i; wref(w, s_in, wivec(w, iv, nin));
    for (int i = 0; i < nout; ++i) iv[i] = nin + np + i; wref(w, s_out, wivec(w, iv, nout));
    size_t ope[1]; wref(w, s_op, wtvec(w, 1, ope));             // operators [1]
    int opsz[7] = { 4, 4, 4, 0, 0, 4, 1 }; size_t op = wtable(w, 7, opsz, fp); wref(w, ope[0], op);
    size_t o_cop = fp[5];
    for (int i = 0; i < nin + np; ++i) iv[i] = i; wref(w, fp[1], wivec(w, iv, nin + np));
    for (int i = 0; i < nout; ++i) iv[i] = nin + np + i; wref(w, fp[2], wivec(w, iv, nout));
    { size_t d = wbvec_open(w, 64 + P->ndesc, 16); wref(w, o_cop, d - 4); uint8_t co[64]; memcpy(co, CO64, 64);
      uint32_t dl = (uint32_t)P->ndesc; memcpy(co + 60, &dl, 4); wraw(w, co, 64); wraw(w, P->desc, P->ndesc); }
    wref(w, s_name, wstr(w, nprog > 1 ? P->sig : "main"));
  }
  wref(w, m_desc, wstr(w, "MLIR Converted."));
  wref(w, m_meta, wtvec(w, 1, e));                              // metadata [1]: min_runtime_version
  int mdsz[2] = { 4, 4 }; size_t md = wtable(w, 2, mdsz, fp); wref(w, e[0], md); w32(w, fp[1], (uint32_t)b_meta);
  wref(w, fp[0], wstr(w, "min_runtime_version"));
  if (nprog > 1) {                                              // SignatureDef: 0 inputs, 1 outputs, 2 signature_key, 4 subgraph_index
    size_t se[G6C_MAXPROG]; wref(w, m_sig, wtvec(w, nprog, se));
    for (int k = 0; k < nprog; ++k) {
      const g6c_prog *P = &pr[k];
      int sdsz[5] = { 4, 4, 4, 0, 4 }; size_t sd = wtable(w, 5, sdsz, fp); wref(w, se[k], sd);
      size_t f_in = fp[0], f_out = fp[1], f_key = fp[2]; w32(w, fp[4], (uint32_t)k);
      for (int io = 0; io < 2; ++io) {                          // TensorMap: 0 name, 1 tensor_index
        const int n = io ? P->nout : P->nin; size_t me[32]; if (n > 32) return 0;
        wref(w, io ? f_out : f_in, wtvec(w, n, me));
        for (int i = 0; i < n; ++i) {
          int tmsz[2] = { 4, 4 }; size_t tm = wtable(w, 2, tmsz, fp); wref(w, me[i], tm);
          w32(w, fp[1], (uint32_t)(io ? P->nin + P->np + i : i)); wref(w, fp[0], wstr(w, io ? P->out[i].name : P->in[i].name));
        }
      }
      wref(w, f_key, wstr(w, P->sig));
    }
  }
  size_t be[256]; if (nb > 256) return 0;
  wref(w, m_buf, wtvec(w, nb, be));
  size_t bdata[256] = { 0 }, big_off = 0, big_size = 0; const char *bige = getenv("G6_TACHYON_BIG"); const int big = bige && *bige == '1';   // G6_TACHYON_BIG=1: the shared weights lie OUTSIDE the flatbuffer, the way TFLite stores models over 2 GB: their Buffer has offset and size (64 bits) and no data
  for (int i = 0; i < nb; ++i) {                                // Buffer: 0 data (only params + metadata carry data)
    int has = i == b_p1 || i == b_meta;
    for (int k = 0; k < nprog; ++k) { int j = i - tb[k] - pr[k].nin; if (j >= 0 && j < pr[k].np && j != 1) has = 1; }
    if (big && i == b_p1) { int b3[3] = { 0, 8, 8 }; size_t t = wtable(w, 3, b3, fp); wref(w, be[i], t); big_off = fp[1]; big_size = fp[2]; continue; }
    int bsz[1] = { has ? 4 : 0 }; size_t t = wtable(w, 1, bsz, fp); wref(w, be[i], t); bdata[i] = fp[0];
  }
  { size_t d = wbvec_open(w, 16, 16); wref(w, bdata[b_meta], d - 4); wraw(w, NULL, 16); }
  for (int pass = 0; pass < 2; ++pass)                          // params: everyone's own first, the shared p1 last (pass 1)
    for (int k = 0; k < (pass ? 1 : nprog); ++k)
      for (int pk = 0; pk < (pass ? 2 : pr[k].np); ++pk) {
        if (pass ? pk != 1 : pk == 1) continue;
        const void *src = pass ? p1 : pr[k].par[pk]; size_t len = pass ? p1len : pr[k].plen[pk];
        size_t tot = (len + 256 + 255) & ~(size_t)255, al = 64;
        if (pass && p1_tail) {                                  // p1 payload at a head_align boundary
          size_t ha = head_align > 64 ? head_align : 64;
          while ((w->n + 4 + 256) % ha) { if (w->b) w->b[w->n] = 0; ++w->n; }
          al = 4;
        }
        if (pass && big) { while (w->n % 64) { if (w->b) w->b[w->n] = 0; ++w->n; } const uint64_t o = w->n, z = tot; wput(w, big_off, &o, 8); wput(w, big_size, &z, 8); }
        else { size_t d = wbvec_open(w, tot, al); wref(w, bdata[pass ? b_p1 : tb[k] + pr[k].nin + pk], d - 4); }
        uint8_t h[256]; memcpy(h, HDR248, 248); uint64_t pl = len; memcpy(h + 248, &pl, 8); wraw(w, h, 256);
        if (pass && p1_payload_off) *p1_payload_off = w->n;
        if (src) wraw(w, src, len); else w->n += len;
        wraw(w, NULL, tot - 256 - len);
      }
  return w->n;
}

// ---- transport
typedef struct ThrContext ThrContext; typedef struct ThrGraph ThrGraph; typedef struct ThrInvocationContext ThrIC;
typedef int ThrStatus; typedef uint64_t ThrH;
static ThrStatus (*thrInitialize)(void); static ThrContext *(*thrContextCreate)(void);
static ThrStatus (*thrVendorSetSystemAttributeStr)(ThrContext *, const char *, const char *);
static ThrStatus (*thrLoadSqContainer)(ThrContext *, int, const void *, size_t, ThrH *), (*thrUnloadSqContainer)(ThrContext *, ThrH);
static ThrGraph *(*thrGraphCreate)(ThrContext *); static ThrStatus (*thrGraphDelete)(ThrGraph *);
static ThrStatus (*thrGraphAddEdge)(ThrGraph *, const char *, int), (*thrGraphAddSqNode)(ThrGraph *, const char *, int);
static ThrStatus (*thrGraphConnectNodeInput)(ThrGraph *, const char *, const char *), (*thrGraphConnectNodeOutput)(ThrGraph *, const char *, const char *);
static ThrStatus (*thrGraphSetInputEdge)(ThrGraph *, const char *), (*thrGraphSetOutputEdge)(ThrGraph *, const char *);
static ThrStatus (*thrGraphAssignSq)(ThrGraph *, const char *, ThrH, const char *), (*thrGraphAnnotateGraph)(ThrGraph *, const char *, const char *);
static ThrStatus (*thrRegisterBufferWithOffset)(ThrContext *, int, void *, size_t, size_t, ThrH *), (*thrUnregisterBuffer)(ThrContext *, ThrH);
static ThrIC *(*thrInvocationContextGet)(ThrGraph *, ThrContext *); static ThrStatus (*thrInvocationContextDelete)(ThrGraph *, ThrIC *);
static ThrStatus (*thrInvocationContextAttachBuffer)(ThrIC *, ThrContext *, const char *, ThrH);
static ThrStatus (*thrInvocationContextDetachBuffer)(ThrIC *, ThrContext *, const char *, ThrH);
static ThrStatus (*thrInvocationContextPrepareForInvoke)(ThrIC *, bool);
static ThrStatus (*thrInvocationContextInvokeOnce)(ThrIC *), (*thrInvocationContextWait)(ThrIC *);
struct ThrMetrics { int version, num_metrics; const char **keys; const int64_t *values; };
static ThrStatus (*thrInvocationContextStartMetricsCollection)(ThrIC *, int), (*thrInvocationContextStopMetricsCollection)(ThrIC *, struct ThrMetrics *);
static int tmet;                                                // G6_TACHYON_METRICS=<level>: device metrics per program, printed at exit
static ThrContext *tctx; static int tach, tps = -1, tmps = -1;  // tach: this process uses the Tachyon transport; power states
#define T_NL 64                                                 // invocation contexts per graph (grown on demand)
#define T_NI 64
#define T_NO 16
static const ThrH TNONE = ~(ThrH)0;
struct tb { ThrH h; };                                          // g6_buf.dev in Tachyon mode
struct tprog { void *desc; size_t ndesc; void *par[8]; size_t plen[8]; int np; g6c_port in[T_NI], out[T_NI]; int nin, nout; char *dir; };
struct tcont; struct tgraph;
struct tspan { const char *lo, *hi; };                          // memory of one input / output (host addresses: views of one buffer overlap correctly)
struct tlane { ThrIC *ic; ThrH h[T_NI + T_NO]; int busy; unsigned long used; struct tspan m[T_NI + T_NO]; int nin, ne, flying, err; };
struct tgraph { struct tcont *c; int idx; struct tprog *p; ThrGraph *tg; struct tlane *l[T_NL]; int nl; struct tgraph *alt, *sib; };
struct tcont { g6_buf *p1; void *own; size_t ownlen; struct tgraph *g[G6C_MAXPROG]; int ng, loaded, failed; ThrH sq; struct tcont *next; };
static struct tcont *tconts; static unsigned long tclock; static char ten[T_NI + T_NO][8];

static int tbad(ThrStatus s, const char *what) { if (!s) return 0; fprintf(stderr, "[g6eng] tachyon: %s -> %d\n", what, s); return 1; }
#define TLOAD(n) do { *(void **)&n = dlsym(L, #n); if (!n) { fprintf(stderr, "[g6eng] tachyon: missing %s\n", #n); return -1; } } while (0)
static int t_open(void) {
  const char *lp = getenv("LD_LIBRARY_PATH"), *v = lp ? strstr(lp, "/vendor/lib64") : NULL, *s = lp ? strstr(lp, "/system/lib64") : NULL;
  if (v && (!s || v < s)) { fprintf(stderr, "[g6eng] tachyon: LD_LIBRARY_PATH lists /vendor/lib64 before /system/lib64; the Tachyon client "
                                    "then aborts (cannot reach the service). Put /system/lib64 first.\n"); return -1; }
  void *L = dlopen("libedgetpu_litert.so", RTLD_NOW | RTLD_LOCAL); if (!L) L = dlopen("/vendor/lib64/libedgetpu_litert.so", RTLD_NOW | RTLD_LOCAL);
  if (!L) { fprintf(stderr, "[g6eng] tachyon: dlopen libedgetpu_litert.so: %s\n", dlerror()); return -1; }
  TLOAD(thrInitialize); TLOAD(thrContextCreate); TLOAD(thrVendorSetSystemAttributeStr); TLOAD(thrLoadSqContainer); TLOAD(thrUnloadSqContainer);
  TLOAD(thrGraphCreate); TLOAD(thrGraphDelete); TLOAD(thrGraphAddEdge); TLOAD(thrGraphAddSqNode); TLOAD(thrGraphConnectNodeInput);
  TLOAD(thrGraphConnectNodeOutput); TLOAD(thrGraphSetInputEdge); TLOAD(thrGraphSetOutputEdge); TLOAD(thrGraphAssignSq); TLOAD(thrGraphAnnotateGraph);
  TLOAD(thrRegisterBufferWithOffset); TLOAD(thrUnregisterBuffer); TLOAD(thrInvocationContextGet); TLOAD(thrInvocationContextDelete);
  TLOAD(thrInvocationContextAttachBuffer); TLOAD(thrInvocationContextDetachBuffer); TLOAD(thrInvocationContextPrepareForInvoke);
  TLOAD(thrInvocationContextInvokeOnce); TLOAD(thrInvocationContextWait);
  *(void **)&thrInvocationContextStartMetricsCollection = dlsym(L, "thrInvocationContextStartMetricsCollection");
  *(void **)&thrInvocationContextStopMetricsCollection = dlsym(L, "thrInvocationContextStopMetricsCollection");
  { const char *e = getenv("G6_TACHYON_METRICS"); tmet = e && *e && thrInvocationContextStartMetricsCollection ? atoi(e) : 0; }
  if (tbad(thrInitialize(), "thrInitialize")) return -1;
  if (!(tctx = thrContextCreate())) { fprintf(stderr, "[g6eng] tachyon: thrContextCreate failed\n"); return -1; }
  if (tbad(thrVendorSetSystemAttributeStr(tctx, "edgetpu_use_tpu_tachyon", "1"), "edgetpu_use_tpu_tachyon")) return -1;
  for (int i = 0; i < T_NI; ++i) snprintf(ten[i], 8, "i%d", i);
  for (int i = 0; i < T_NO; ++i) snprintf(ten[T_NI + i], 8, "o%d", i);
  tach = 1; return 0;
}
struct tmrec { ThrIC *ic; const char *dir; struct tmrec *next; }; static struct tmrec *tmlist;
static void t_met_dump(void) {                                  // sum each metric per program dir over its contexts
  struct agg { const char *dir; char key[64]; long long v; } a[256]; int na = 0;
  for (struct tmrec *r = tmlist; r; r = r->next) {
    struct ThrMetrics m = { 0 }; if (thrInvocationContextStopMetricsCollection(r->ic, &m)) continue;
    for (int i = 0; i < m.num_metrics; ++i) {
      int k = 0; while (k < na && (strcmp(a[k].dir, r->dir) || strcmp(a[k].key, m.keys[i]))) ++k;
      if (k == na && na < 256) { a[na].dir = r->dir; snprintf(a[na].key, 64, "%s", m.keys[i]); a[na].v = 0; ++na; }
      if (k < na) a[k].v += m.values[i];
    }
  }
  for (int k = 0; k < na; ++k) fprintf(stderr, "[g6eng] tachyon metrics %s: %s = %lld\n", a[k].dir, a[k].key, a[k].v);
}
static void t_met_add(ThrIC *ic, const char *dir) {
  if (!tmet || thrInvocationContextStartMetricsCollection(ic, tmet)) return;
  struct tmrec *r = malloc(sizeof *r); r->ic = ic; r->dir = strdup(dir); r->next = tmlist; if (!tmlist) atexit(t_met_dump); tmlist = r;
}
static void t_met_drop(const ThrIC *ic) { for (struct tmrec **pp = &tmlist; *pp;) { struct tmrec *r = *pp; if (r->ic != ic) { pp = &r->next; continue; } *pp = r->next; free((void *)r->dir); free(r); } }   // the context goes away
static int t_reg(g6_buf *b, size_t off) {                       // register b (dma-buf fd, window [off, off + size)) with the service
  struct tb *t = calloc(1, sizeof *t); int fd = b->fd;
  if (!t || tbad(thrRegisterBufferWithOffset(tctx, 3 /* dma-buf */, &fd, off, b->size, &t->h), "RegisterBuffer")) { free(t); return -1; }
  b->dev = t; return 0;
}
static void t_detach(ThrH h);
static void t_unreg(g6_buf *b) { if (b->dev) { t_detach(((struct tb *)b->dev)->h); thrUnregisterBuffer(tctx, ((struct tb *)b->dev)->h); free(b->dev); b->dev = NULL; } }
static void t_prog_free(struct tprog *p) { if (!p) return; free(p->desc); for (int k = 0; k < 8; ++k) free(p->par[k]); free(p->dir); free(p); }
static struct tprog *t_prog_load(const char *dir) {
  char path[600]; struct tprog *p = calloc(1, sizeof *p); p->dir = strdup(dir);
  snprintf(path, sizeof path, "%s/desc.bin", dir); if (!(p->desc = read_file(path, &p->ndesc))) { fprintf(stderr, "[g6eng] missing %s\n", path); t_prog_free(p); return NULL; }
  if (g6c_desc_io(p->desc, p->ndesc, p->in, &p->nin, p->out, &p->nout, T_NI) || p->nout > T_NO) { fprintf(stderr, "[g6eng] tachyon: cannot read the I/O ports of %s\n", path); t_prog_free(p); return NULL; }
  for (int k = 0; k < 8; ++k) { snprintf(path, sizeof path, "%s/p%d.bin", dir, k); if (!access(path, R_OK)) p->np = k + 1; }
  if (p->np < 2) p->np = 2;
  for (int k = 0; k < p->np; ++k) if (k != 1) { snprintf(path, sizeof path, "%s/p%d.bin", dir, k); if (!(p->par[k] = read_file(path, &p->plen[k]))) { fprintf(stderr, "[g6eng] missing %s\n", path); t_prog_free(p); return NULL; } }
  return p;
}
static struct tgraph *t_add(struct tcont *c, struct tprog *p) {
  struct tgraph *g = calloc(1, sizeof *g); g->c = c; g->p = p; g->idx = c->ng; c->g[c->ng++] = g; return g;
}
static struct tgraph *t_bind_buf(struct tprog *p, g6_buf *b) {  // join the pending container of b, else start a new one
  struct tcont *c = tconts;
  for (; c; c = c->next) if (c->p1 == b && !c->loaded && !c->failed && c->ng < G6C_MAXPROG) break;
  if (!c) {
    for (struct tcont *o = tconts; o; o = o->next) if (o->p1 == b && o->loaded) { fprintf(stderr, "[g6eng] tachyon: %s bound to a weight buffer whose container "
      "is already loaded: one more copy of the weights\n", p->dir); break; }
    c = calloc(1, sizeof *c); c->p1 = b; c->next = tconts; tconts = c;
  }
  return t_add(c, p);
}
static int t_load(struct tcont *c) {                            // build + load the container, then one SouthBound graph per program
  if (c->loaded) return 0; if (c->failed) return -1;
  g6c_prog pr[G6C_MAXPROG]; char sig[G6C_MAXPROG][8];
  for (int k = 0; k < c->ng; ++k) {
    struct tprog *p = c->g[k]->p; g6c_prog *q = &pr[k]; memset(q, 0, sizeof *q);
    q->desc = p->desc; q->ndesc = p->ndesc; q->in = p->in; q->out = p->out; q->nin = p->nin; q->nout = p->nout; q->np = p->np;
    for (int j = 0; j < 8; ++j) { q->par[j] = p->par[j]; q->plen[j] = p->plen[j]; }
    snprintf(sig[k], 8, "f%d", k); q->sig = sig[k];
  }
  const void *w = c->p1 ? c->p1->host : c->own; size_t wl = c->p1 ? c->p1->size : c->ownlen;
  if (c->p1 && !w) { fprintf(stderr, "[g6eng] tachyon: weight buffer released before its container loaded\n"); c->failed = 1; return -1; }
  size_t n = g6c_build(NULL, pr, c->ng, w, wl, 0, 64, NULL); void *m = NULL; if (n && posix_memalign(&m, 4096, n)) m = NULL;
  if (!m || g6c_build(m, pr, c->ng, w, wl, 0, 64, NULL) != n) { fprintf(stderr, "[g6eng] tachyon: container build failed (%zu B)\n", n); free(m); c->failed = 1; return -1; }
  { const char *dp = getenv("G6_TACHYON_DUMP"); if (dp) { FILE *f = fopen(dp, "wb"); if (f) { fwrite(m, 1, n, f); fclose(f); } } }
  ThrStatus st = thrLoadSqContainer(tctx, 2 /* MlModel */, m, n, &c->sq);   // the bytes are parsed lazily, at the first
  if (tbad(st, "LoadSqContainer")) { free(m); c->failed = 1; return -1; }     // InvocationContextGet: keep m until then
  for (int k = 0; k < c->ng; ++k) {
    struct tgraph *g = c->g[k]; struct tprog *p = g->p; ThrGraph *tg = g->tg = thrGraphCreate(tctx);
    if (!tg) { c->failed = 1; return -1; }
    int e = tbad(thrGraphAddSqNode(tg, "n", 2 /* NPU */), "AddSqNode");
    for (int i = 0; i < p->nin && !e; ++i) e = thrGraphAddEdge(tg, ten[i], 1) || thrGraphConnectNodeInput(tg, "n", ten[i]) || thrGraphSetInputEdge(tg, ten[i]);
    for (int i = 0; i < p->nout && !e; ++i) e = thrGraphAddEdge(tg, ten[T_NI + i], 1) || thrGraphConnectNodeOutput(tg, "n", ten[T_NI + i]) || thrGraphSetOutputEdge(tg, ten[T_NI + i]);
    if (e || tbad(thrGraphAssignSq(tg, "n", c->sq, c->ng > 1 ? sig[k] : NULL), "AssignSq")) { fprintf(stderr, "[g6eng] tachyon: graph setup failed for %s\n", p->dir); free(m); c->failed = 1; return -1; }
    const char *an = getenv("G6_TACHYON_ANN"); char defan[128];  // "key=value,...": graph annotations; default = g6_open's power states
    if (!an && tps >= 0) { snprintf(defan, sizeof defan, "edgetpu_device_power_state=%d,edgetpu_memory_power_state=%d", tps, tmps >= 0 ? tmps : tps); an = defan; }
    if (an && *an) { char *dup = strdup(an), *sv = NULL;
      for (char *kv = strtok_r(dup, ",", &sv); kv; kv = strtok_r(NULL, ",", &sv)) { char *eq = strchr(kv, '='); if (!eq) continue; *eq = 0;
        if (thrGraphAnnotateGraph(tg, kv, eq + 1)) fprintf(stderr, "[g6eng] tachyon: annotation %s=%s refused\n", kv, eq + 1); }
      free(dup); }
    struct tlane *x = g->l[0] = calloc(1, sizeof *x);           // first context now: the service reads the container here
    if (!(x->ic = thrInvocationContextGet(tg, tctx))) { fprintf(stderr, "[g6eng] tachyon: InvocationContextGet failed for %s\n", p->dir); free(m); c->failed = 1; return -1; }
    for (int i = 0; i < T_NI + T_NO; ++i) x->h[i] = TNONE;
    g->nl = 1; t_met_add(x->ic, p->dir);
  }
  free(m); c->loaded = 1; return 0;
}
// The service does NOT run queued requests in order when one reads what an earlier one writes (12-23, found on the G4: 20-26 of 60 chains of 12
// runs wrong). So a run first waits for every run still in flight that writes what it reads or writes, or reads what it writes. Independent runs overlap.
#define T_FLY 256
static struct tlane *tfly[T_FLY]; static int nfly;
static int t_finish(struct tlane *l) {                           // wait once, remember the result
  if (l->flying) { l->err = tbad(thrInvocationContextWait(l->ic), "Wait"); l->flying = 0; for (int i = 0; i < nfly; ++i) if (tfly[i] == l) { tfly[i] = tfly[--nfly]; break; } }
  return l->err;
}
static int t_conflict(const struct tlane *a, const struct tlane *b) {   // a in flight, b about to start
  for (int i = 0; i < a->ne; ++i) for (int k = 0; k < b->ne; ++k)
    if ((i >= a->nin || k >= b->nin) && a->m[i].lo < b->m[k].hi && b->m[k].lo < a->m[i].hi) return 1;
  return 0;
}
static int t_start(struct tlane *l) {
  static int off = -1; if (off < 0) off = getenv("G6_TACHYON_NO_ORDER") != NULL;   // TEST only: shows the problem
  for (int i = 0; !off && i < nfly;) { if (t_conflict(tfly[i], l)) { if (t_finish(tfly[i])) return 1; i = 0; } else ++i; }
  if (nfly == T_FLY && t_finish(tfly[0])) return 1;
  if (tbad(thrInvocationContextInvokeOnce(l->ic), "InvokeOnce")) return 1;
  l->flying = 1; l->err = 0; tfly[nfly++] = l; return 0;
}
static struct tlane *t_prepare(struct tgraph *g, g6_buf **in, int nin, g6_buf **out, int nout) {
  if (g->alt) g = g->alt;
  if (nin != g->p->nin || nout != g->p->nout) { fprintf(stderr, "[g6eng] tachyon: %s takes %d inputs / %d outputs, got %d / %d\n", g->p->dir, g->p->nin, g->p->nout, nin, nout); return NULL; }
  if (t_load(g->c)) return NULL;
  ThrH want[T_NI + T_NO]; const int ne = nin + nout;
  for (int i = 0; i < ne; ++i) { g6_buf *b = i < nin ? in[i] : out[i - nin]; if (!b || !b->dev) { fprintf(stderr, "[g6eng] tachyon: unregistered buffer\n"); return NULL; } want[i] = ((struct tb *)b->dev)->h; }
  struct tlane *l = NULL;
  for (int k = 0; k < g->nl; ++k) {
    struct tlane *x = g->l[k]; if (x->busy) continue;
    int same = 1; for (int i = 0; i < ne && same; ++i) same = x->h[i] == want[i];
    if (same) { l = x; goto hit; }
    if (!l || x->used < l->used) l = x;
  }
  if (g->nl < T_NL) {                                           // a new context while there is room: one per buffer set seen
    struct tlane *x = calloc(1, sizeof *x);                     // (re-attaching + preparing costs ~0.6 ms per call)
    if (!x || !(x->ic = thrInvocationContextGet(g->tg, tctx))) { free(x); fprintf(stderr, "[g6eng] tachyon: InvocationContextGet failed\n"); if (!l) return NULL; }
    else { for (int i = 0; i < T_NI + T_NO; ++i) x->h[i] = TNONE; g->l[g->nl++] = x; l = x; t_met_add(x->ic, g->p->dir); }
  }
  if (!l) { fprintf(stderr, "[g6eng] tachyon: all %d contexts of %s busy\n", T_NL, g->p->dir); return NULL; }
  for (int i = 0; i < ne; ++i) {
    if (l->h[i] == want[i]) continue;
    const char *en = i < nin ? ten[i] : ten[T_NI + i - nin];
    if (l->h[i] != TNONE) thrInvocationContextDetachBuffer(l->ic, tctx, en, l->h[i]);
    if (tbad(thrInvocationContextAttachBuffer(l->ic, tctx, en, want[i]), "AttachBuffer")) { l->h[i] = TNONE; return NULL; }
    l->h[i] = want[i];
  }
  if (tbad(thrInvocationContextPrepareForInvoke(l->ic, false), "PrepareForInvoke")) return NULL;
hit:
  l->nin = nin; l->ne = ne; for (int i = 0; i < ne; ++i) { const g6_buf *b = i < nin ? in[i] : out[i - nin]; const char *lo = b->host ? (const char *)b->host : (const char *)b; l->m[i] = (struct tspan){ lo, lo + (b->host ? b->size : 1) }; }
  l->busy = 1; l->used = ++tclock; return l;
}
// ---- a chain of programs as ONE service graph (g6_chain_begin / g6_chain_end). Every run the host waits for costs a round trip through the service
// (~0.6-0.9 ms); a graph costs one for all of its nodes. Submits between begin and end are only recorded. Memory becomes edges: a port that starts at the
// same address as an earlier output reads that output's edge, every write makes a new edge. Overlaps no edge shows must be ordered by the edges that are
// there, else the runs go out one by one as before. Structures are kept (a chain repeats per token), with one invocation context per set of buffers.
#define T_CH 320
#define T_CE 2400
struct tcall { struct tgraph *g; int nin, nout, e0; };           // e0: first entry of its ports in cid / cbuf
struct tcic { ThrIC *ic; ThrH *h; unsigned long used; };
struct tchain { int n, np, ne, bad; struct tgraph **g; unsigned short *id; char (*en)[8], (*nn)[8]; ThrGraph *tg; struct tcic x[8]; int nx; struct tchain *next; };
static struct tcall ccall[T_CH]; static g6_buf *cbuf[T_CE]; static unsigned short cid[T_CE]; static int crec, cn, cnp, cover;
static struct tlane ctok; static struct tchain *chains;
static const char *t_lo(const g6_buf *b) { return b->host ? (const char *)b->host : (const char *)b; }
static size_t t_sz(const g6_buf *b) { return b->host ? b->size : 1; }
static struct tlane *t_record(struct tgraph *g, g6_buf **in, int nin, g6_buf **out, int nout) {
  if (g->alt) g = g->alt;
  if (nin != g->p->nin || nout != g->p->nout) { fprintf(stderr, "[g6eng] tachyon: %s takes %d inputs / %d outputs, got %d / %d\n", g->p->dir, g->p->nin, g->p->nout, nin, nout); return NULL; }
  if (cn == T_CH || cnp + nin + nout > T_CE) { cover = 1; return NULL; }
  for (int i = 0; i < nin + nout; ++i) { g6_buf *b = i < nin ? in[i] : out[i - nin]; if (!b || !b->dev) { fprintf(stderr, "[g6eng] tachyon: unregistered buffer\n"); return NULL; } cbuf[cnp + i] = b; }
  ccall[cn++] = (struct tcall){ g, nin, nout, cnp }; cnp += nin + nout; ctok.busy = 1; ctok.flying = 0; ctok.err = 0; return &ctok;
}
// A buffer goes while programs that have used it stay loaded: their contexts still have it attached, which keeps its memory, and a later buffer with the same
// handle would look like the old one. Take it out of every context (the next call there attaches and prepares again).
static void t_detach(ThrH h) {
  for (struct tcont *c = tconts; c; c = c->next) for (int k = 0; k < c->ng; ++k) { struct tgraph *g = c->g[k];
    for (int n = 0; n < g->nl; ++n) { struct tlane *l = g->l[n]; for (int i = 0; i < T_NI + T_NO; ++i) if (l->h[i] == h) {
      if (l->flying) t_finish(l); thrInvocationContextDetachBuffer(l->ic, tctx, i < g->p->nin ? ten[i] : ten[T_NI + i - g->p->nin], h); l->h[i] = TNONE; } } }
  for (struct tchain *c = chains; c; c = c->next) for (int k = 0; k < c->nx; ++k) for (int i = 0; i < c->ne; ++i) if (c->x[k].h[i] == h) {
    thrInvocationContextDetachBuffer(c->x[k].ic, tctx, c->en[i], h); c->x[k].h[i] = TNONE; }
}
static int t_chain_ordered(int ne, const int *prod) {            // is every overlap with a write covered by a path of edges?
  static uint64_t reach[T_CH][(T_CH + 63) / 64]; (void)ne; memset(reach, 0, sizeof reach);
  for (int j = 0; j < cn; ++j) for (int i = 0; i < ccall[j].nin; ++i) { const int p = prod[cid[ccall[j].e0 + i]]; if (p >= 0) { for (int w = 0; w < (T_CH + 63) / 64; ++w) reach[j][w] |= reach[p][w]; reach[j][p >> 6] |= 1ull << (p & 63); } }
  for (int j = 1; j < cn; ++j) for (int k = 0; k < j; ++k) { if (reach[j][k >> 6] >> (k & 63) & 1) continue; const struct tcall *a = &ccall[k], *b = &ccall[j];
    for (int x = 0; x < a->nin + a->nout; ++x) for (int y = 0; y < b->nin + b->nout; ++y) if (x >= a->nin || y >= b->nin) { const g6_buf *p = cbuf[a->e0 + x], *q = cbuf[b->e0 + y];
      if (t_lo(p) < t_lo(q) + t_sz(q) && t_lo(q) < t_lo(p) + t_sz(p)) { static int told; if (!told++) fprintf(stderr, "[g6eng] tachyon: chain: runs %d (%s) and %d (%s) share memory without an edge\n", k, a->g->p->dir, j, b->g->p->dir); return 0; } } }
  return 1;
}
static int t_chain_build(struct tchain *c, const int *prod, const unsigned char *used) {
  const double t0 = g6_now_ms(); if (!(c->tg = thrGraphCreate(tctx))) return -1;
  c->en = malloc((size_t)c->ne * 8); c->nn = malloc((size_t)c->n * 8); int e = !c->en || !c->nn;
  for (int i = 0; i < c->ne && !e; ++i) { snprintf(c->en[i], 8, "e%d", i); e = thrGraphAddEdge(c->tg, c->en[i], 1); }
  for (int j = 0, at = 0; j < c->n && !e; ++j) { struct tgraph *g = c->g[j]; snprintf(c->nn[j], 8, "n%d", j); e = thrGraphAddSqNode(c->tg, c->nn[j], 2);
    for (int i = 0; i < g->p->nin && !e; ++i) e = thrGraphConnectNodeInput(c->tg, c->nn[j], c->en[c->id[at++]]);
    for (int i = 0; i < g->p->nout && !e; ++i) e = thrGraphConnectNodeOutput(c->tg, c->nn[j], c->en[c->id[at++]]);
    char sig[8]; snprintf(sig, sizeof sig, "f%d", g->idx); if (!e) e = thrGraphAssignSq(c->tg, c->nn[j], g->c->sq, g->c->ng > 1 ? sig : NULL); }
  for (int i = 0; i < c->ne && !e; ++i) e = prod[i] < 0 ? thrGraphSetInputEdge(c->tg, c->en[i]) : used[i] ? 0 : thrGraphSetOutputEdge(c->tg, c->en[i]);
  if (!e && tps >= 0) { char v[16]; snprintf(v, sizeof v, "%d", tps); thrGraphAnnotateGraph(c->tg, "edgetpu_device_power_state", v); snprintf(v, sizeof v, "%d", tmps >= 0 ? tmps : tps); thrGraphAnnotateGraph(c->tg, "edgetpu_memory_power_state", v); }
  if (e) fprintf(stderr, "[g6eng] tachyon: chain of %d programs refused\n", c->n); else fprintf(stderr, "[g6eng] tachyon: %d programs as one graph, %d edges, %.0f ms\n", c->n, c->ne, g6_now_ms() - t0);
  return e ? -1 : 0;
}
static int t_chain_run(void) {                                   // 0 ok, 1 = failed, -1 = not possible as one graph
  static int prod[T_CE]; static unsigned char used[T_CE]; static g6_buf *eb[T_CE]; int ne = 0;
  for (int j = 0; j < cn; ++j) { const struct tcall *a = &ccall[j]; if (t_load(a->g->c)) return -1;
    for (int i = 0; i < a->nin + a->nout; ++i) { g6_buf *b = cbuf[a->e0 + i]; int k = -1;
      if (i < a->nin) for (k = ne - 1; k >= 0; --k) if (t_lo(eb[k]) == t_lo(b)) break;
      if (k < 0) { k = ne++; prod[k] = i < a->nin ? -1 : j; used[k] = 0; eb[k] = b; }
      if (i < a->nin) used[k] = 1; if (t_sz(b) > t_sz(eb[k])) eb[k] = b; cid[a->e0 + i] = (unsigned short)k; } }
  struct tchain *c = chains; for (; c; c = c->next) if (c->n == cn && c->np == cnp && !memcmp(c->id, cid, (size_t)cnp * 2)) { int j = 0; while (j < cn && c->g[j] == ccall[j].g) ++j; if (j == cn) break; }
  if (!c) { c = calloc(1, sizeof *c); c->n = cn; c->np = cnp; c->ne = ne; c->g = malloc(sizeof *c->g * (size_t)cn); c->id = malloc((size_t)cnp * 2); for (int j = 0; j < cn; ++j) c->g[j] = ccall[j].g; memcpy(c->id, cid, (size_t)cnp * 2); c->next = chains; chains = c;
    c->bad = !t_chain_ordered(ne, prod) || t_chain_build(c, prod, used); }
  if (c->bad) return -1;
  struct tcic *x = NULL; int hit = 0;
  for (int k = 0; k < c->nx && !hit; ++k) { int i = 0; while (i < ne && c->x[k].h[i] == ((struct tb *)eb[i]->dev)->h) ++i; if (i == ne) { x = &c->x[k]; hit = 1; } else if (!x || c->x[k].used < x->used) x = &c->x[k]; }
  if (!hit) {
    if (c->nx < 8) { ThrIC *ic = thrInvocationContextGet(c->tg, tctx); if (!ic) { if (!x) { fprintf(stderr, "[g6eng] tachyon: no invocation context for the chain\n"); c->bad = 1; return -1; } } else { x = &c->x[c->nx++]; x->ic = ic; x->h = malloc(sizeof(ThrH) * (size_t)ne); for (int i = 0; i < ne; ++i) x->h[i] = TNONE; } }
    if (!t_chain_ordered(ne, prod)) return -1;
    for (int i = 0; i < ne; ++i) { const ThrH h = ((struct tb *)eb[i]->dev)->h; if (x->h[i] == h) continue;
      if (x->h[i] != TNONE) thrInvocationContextDetachBuffer(x->ic, tctx, c->en[i], x->h[i]);
      if (tbad(thrInvocationContextAttachBuffer(x->ic, tctx, c->en[i], h), "AttachBuffer (chain)")) { x->h[i] = TNONE; c->bad = 1; return -1; } x->h[i] = h; }
    if (tbad(thrInvocationContextPrepareForInvoke(x->ic, false), "PrepareForInvoke (chain)")) { c->bad = 1; return -1; } }
  x->used = ++tclock; while (nfly) t_finish(tfly[0]);            // nothing else of this process in flight
  if (tbad(thrInvocationContextInvokeOnce(x->ic), "InvokeOnce (chain)") || tbad(thrInvocationContextWait(x->ic), "Wait (chain)")) { c->bad = 1; return 1; }
  return 0;
}
static int t_chain_end(void) {
  crec = 0; if (cover) { fprintf(stderr, "[g6eng] tachyon: chain too long\n"); cover = 0; cn = cnp = 0; return 1; }
  int r = cn ? t_chain_run() : 0;
  if (r < 0) { static struct tlane *ls[T_CH]; int nl = 0; r = 0;   // as before: every run on its own, t_start keeps the order
    for (int j = 0; j < cn && !r; ++j) { struct tcall *a = &ccall[j]; struct tlane *l = t_prepare(a->g, &cbuf[a->e0], a->nin, &cbuf[a->e0 + a->nin], a->nout); if (!l || t_start(l)) r = 1; if (l) ls[nl++] = l; }
    for (int j = 0; j < nl; ++j) { r |= t_finish(ls[j]); ls[j]->busy = 0; } }
  cn = cnp = 0; ctok.err = r; return r;
}
static int t_set_param(struct tgraph *g, int idx, g6_buf *b) {   // weight swap = switch to the program's graph on b's container
  if (idx != 1) { fprintf(stderr, "[g6eng] tachyon: only param 1 (weights) can be swapped\n"); return 1; }
  if (g->c->p1 == b) { g->alt = NULL; return 0; }
  for (struct tgraph *s = g->sib; s; s = s->sib) if (s->c->p1 == b) { g->alt = s; return 0; }
  struct tgraph *s = t_bind_buf(g->p, b); s->sib = g->sib; g->sib = s; g->alt = s; return 0;
}
static void t_free_graph(struct tgraph *g) {
  for (int k = 0; k < g->nl; ++k) t_finish(g->l[k]);               // nothing of it may stay in flight
  for (int k = 0; k < g->nl; ++k) { if (g->l[k]->ic) { t_met_drop(g->l[k]->ic); thrInvocationContextDelete(g->tg, g->l[k]->ic); } free(g->l[k]); }
  if (g->tg) thrGraphDelete(g->tg);
  struct tcont *c = g->c; int j = 0;
  for (int k = 0; k < c->ng; ++k) if (c->g[k] != g) c->g[j++] = c->g[k];
  c->ng = j; free(g);
  if (!c->ng) {
    if (c->loaded) thrUnloadSqContainer(tctx, c->sq);
    struct tcont **pp = &tconts; while (*pp && *pp != c) pp = &(*pp)->next; if (*pp) *pp = c->next;
    free(c->own); free(c);
  }
}
static int t_unbind(struct tgraph *g) {
  for (struct tgraph *s = g->sib, *n; s; s = n) { n = s->sib; t_free_graph(s); }
  t_free_graph(g); return 0;
}
