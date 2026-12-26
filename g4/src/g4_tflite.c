// g4_tflite — a minimal reader for the parts of the tflite FlatBuffer libnpu_g4 needs. The file is not trusted: every number is read through
// u8/u16/u32/u64 (0 outside the file), every length through span() (0 if it leaves the file). tests/bad_tflite_test.c feeds it damaged files.
#include "g4_tflite.h"

#include <string.h>

typedef struct { const uint8_t *b; size_t n; } fb;
static uint32_t u32(fb f, size_t o) { uint32_t v = 0; if (f.n >= 4 && o <= f.n - 4) memcpy(&v, f.b + o, 4); return v; }
static uint16_t u16(fb f, size_t o) { uint16_t v = 0; if (f.n >= 2 && o <= f.n - 2) memcpy(&v, f.b + o, 2); return v; }
static uint64_t u64(fb f, size_t o) { uint64_t v = 0; if (f.n >= 8 && o <= f.n - 8) memcpy(&v, f.b + o, 8); return v; }
static uint8_t u8(fb f, size_t o) { return o < f.n ? f.b[o] : 0; }
static size_t span(fb f, size_t o, uint64_t len) { return o <= f.n && len <= f.n - o ? (size_t)len : 0; }   // LEN if [o, o + len) is in the file
static size_t fld(fb f, size_t t, int i) {   // offset of table T's field I, 0 if absent
  size_t vt = t - (int32_t)u32(f, t); uint16_t vs = u16(f, vt);
  if (4 + 2 * i >= vs) return 0;
  uint16_t o = u16(f, vt + 4 + 2 * i); return o ? t + o : 0;
}
static size_t ref(fb f, size_t a) { return a ? a + u32(f, a) : 0; }
static uint32_t vlen(fb f, size_t v) { uint32_t n = v ? u32(f, v) : 0; return n && span(f, v + 4, 4ull * n) ? n : 0; }   // vectors of offsets or int32
static size_t bytes(fb f, size_t v) { return v ? span(f, v + 4, u32(f, v)) : 0; }                                          // vectors of bytes, strings
static void name(fb f, size_t v, char *o, size_t cap) { size_t n = bytes(f, v), k = 0; for (; k < n && k + 1 < cap && f.b[v + 4 + k]; k++) o[k] = (char)f.b[v + 4 + k]; o[k] = 0; }
static size_t vtab(fb f, size_t v, uint32_t k) { return ref(f, v + 4 + 4 * k); }
static int32_t vint(fb f, size_t v, uint32_t k) { return (int32_t)u32(f, v + 4 + 4 * k); }
static int is_tflite(fb f) { return f.n > 8 && !memcmp(f.b + 4, "TFL3", 4); }

// buffer BI's data: inline, or an (offset, size) into the file after the FlatBuffer
static const uint8_t *buffer(fb f, uint32_t bi, uint64_t *n) {
  size_t bufs = ref(f, fld(f, u32(f, 0), 4)); *n = 0; if (bi >= vlen(f, bufs)) return NULL;
  size_t bu = vtab(f, bufs, bi), dv = fld(f, bu, 0);
  if (dv) { size_t v = ref(f, dv); *n = bytes(f, v); return *n ? f.b + v + 4 : NULL; }
  size_t fo = fld(f, bu, 1), fs = fld(f, bu, 2); uint64_t o = fo ? u64(f, fo) : 0;
  *n = fs ? span(f, o, u64(f, fs)) : 0;
  return *n ? f.b + o : NULL;
}

size_t g4_tfl_size(const void *tfl, size_t max) {
  fb f = {tfl, max}; if (!is_tflite(f)) return 0;
  size_t bufs = ref(f, fld(f, u32(f, 0), 4)), end = 0;
  for (uint32_t i = 0; i < vlen(f, bufs); i++) {
    size_t bu = vtab(f, bufs, i), fo = fld(f, bu, 1), fs = fld(f, bu, 2);
    uint64_t o = fo ? u64(f, fo) : 0, l = fs ? u64(f, fs) : 0;
    if (o && l && l <= UINT64_MAX - o && o + l > end) end = o + l;
  }
  if (!end) {   // all inline: the FlatBuffer alone (no size field; take the furthest vector end we know of)
    for (uint32_t i = 0; i < vlen(f, bufs); i++) {
      size_t dv = fld(f, vtab(f, bufs, i), 0); if (!dv) continue;
      size_t v = ref(f, dv), l = bytes(f, v); if (l && v + 4 + l > end) end = v + 4 + l;
    }
  }
  return end > max ? max : end;
}

int g4_tfl_programs(const void *tfl, size_t n, uint64_t base_va, g4_tfl_prog *p, int maxp) {
  fb f = {tfl, n}; if (!is_tflite(f)) return -1;
  size_t subs = ref(f, fld(f, u32(f, 0), 2));
  int np = 0;
  for (uint32_t s = 0; s < vlen(f, subs) && np < maxp; s++, np++) {
    size_t sg = vtab(f, subs, s), tens = ref(f, fld(f, sg, 0)), ops = ref(f, fld(f, sg, 3));
    g4_tfl_prog *P = &p[np]; memset(P, 0, sizeof *P);
    name(f, ref(f, fld(f, sg, 4)), P->name, sizeof P->name);
    if (vlen(f, ops) != 1) return -1;
    size_t op = vtab(f, ops, 0), co = ref(f, fld(f, op, 5)), ins = ref(f, fld(f, op, 1));
    if (co) { if (!(P->ndgc = bytes(f, co))) return -1; P->dgc = f.b + co + 4; }
    else {      // a large one is after the FlatBuffer: large_custom_options_offset and _size
      size_t lo = fld(f, op, 9), ls = fld(f, op, 10); if (!lo || !ls) return -1;
      uint64_t o = u64(f, lo), n64 = u64(f, ls); if (!n64 || o > f.n || n64 > f.n - o) return -1;
      P->dgc = f.b + o; P->ndgc = n64;
    }
    for (uint32_t k = 0; k < vlen(f, ins); k++) {
      int32_t ti = vint(f, ins, k); if (ti < 0 || (uint32_t)ti >= vlen(f, tens)) continue;
      size_t t = vtab(f, tens, (uint32_t)ti), bf = fld(f, t, 2); uint32_t bi = bf ? u32(f, bf) : 0; uint64_t bn;
      const uint8_t *d = bi ? buffer(f, bi, &bn) : NULL;
      if (!d || bn <= 0x100) continue;
      if (P->n_ext >= G4_MAX_SEG) return -1;
      P->ext_va[P->n_ext++] = base_va + (uint64_t)(d - f.b) + 0x100;
    }
  }
  return np;
}

int g4_tfl_find_const(const void *tfl, size_t n, int sgi, int type, int rank, g4_tfl_tensor *out) {
  fb f = {tfl, n}; if (!is_tflite(f)) return -1;
  size_t subs = ref(f, fld(f, u32(f, 0), 2));
  if (sgi < 0 || (uint32_t)sgi >= vlen(f, subs) || rank > 8) return -1;
  size_t tens = ref(f, fld(f, vtab(f, subs, (uint32_t)sgi), 0));
  for (uint32_t i = 0; i < vlen(f, tens); i++) {
    size_t t = vtab(f, tens, i), sh = ref(f, fld(f, t, 0)), ty = fld(f, t, 1), bf = fld(f, t, 2);
    if ((ty ? u8(f, ty) : 0) != type || vlen(f, sh) != (uint32_t)rank || !bf) continue;
    uint64_t bn; const uint8_t *d = buffer(f, u32(f, bf), &bn); if (!d) continue;
    memset(out, 0, sizeof *out); out->rank = rank; out->type = type; out->data = d; out->size = bn;
    for (int k = 0; k < rank; k++) out->shape[k] = vint(f, sh, (uint32_t)k);
    name(f, ref(f, fld(f, t, 3)), out->name, sizeof out->name);
    size_t q = ref(f, fld(f, t, 4)), sc = q ? ref(f, fld(f, q, 2)) : 0;
    if (sc) { out->scale = (const float *)(f.b + sc + 4); out->nscale = (int)vlen(f, sc); }
    return 0;
  }
  return -1;
}
