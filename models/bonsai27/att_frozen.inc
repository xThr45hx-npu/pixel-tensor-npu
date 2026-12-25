// Attention cache as live NPU weights (2026-12-23). The int4 K and V codes of the cache ARE the FULLY_CONNECTED
// weights of the attention programs (their parameter buffer p1), rewritten in place by the CPU. The NPU then streams them like model weights instead of
// converting runtime operands on every call (AC* programs).
//   block   = BL = 4096 positions: 8 weight blobs (K, V x 4 kv heads) of BL*128 B. attn_w/N{1,4}: one block, mask per token (any fill, any visibility).
//   segment = NB = 4 blocks = 16384 positions, one buffer per layer.               attn_w/L{1,4}: a whole segment, every row visible.
// Both read the same memory (N through an offset view). Per block and kv head the programs return o = sum e V, row max m, row sum l; the CPU merges (log-sum-exp).
// Cache row = 128 B, nibble = code + 8, even dim low. K weights: a byte permutation of the row; V weights: two positions per byte.
enum { BL = 4096, NB = 4, BR = BL / 512, BLOB = BL * (AHD / 2) };
#define WKB(p, i) ((((size_t)(((p) >> 5) % BR) * 8 + ((i) >> 4)) * 16 + ((p) >> 5) / BR) * 512 + (size_t)((i) & 15) * 32 + ((p) & 31))
typedef struct { Buf w, ks, vs, wb[NB], ksb[NB], vsb[NB]; } WSeg;   // w: per block K heads 0..3, V heads 0..3 (order of all four programs, layb.py); ks / vs [NB][KVH][BL]
// The firmware holds a few hundred registered programs at most (RESOURCE_EXHAUSTED at 640), so programs are not registered per buffer: each has a small pool, one entry per
// request of an attention call, whose weight buffer is set (Graph_SetExternalParameter) while nothing is in flight (every attention call starts and ends drained).
typedef struct { void *desc; size_t dn; Buf p0, p2; void *g[MAXSEG], *cur[MAXSEG]; } WProg; static WProg g_wL[2], g_wN[2]; static int g_wreg;
static int g_w, g_wlen[2][2][MAXB]; static WSeg *g_wseg[NL][MAXSEG]; static Buf g_wmask[2][2], g_wzero[2]; static double g_wmerge_ms; static long g_wcalls[2], g_wskip, g_wunits;
#define WB(ws, b, k, g) ((uint8_t *)(ws)->w.host + ((size_t)(b) * 2 * KVH + (k) * KVH + (g)) * BLOB)
static void w_tr16(const uint8_t *s, size_t ss, uint8_t *d, size_t ds) {   // 16x16 byte transpose
  uint8x16_t a[16], b[16]; for (int i = 0; i < 16; ++i) a[i] = vld1q_u8(s + i * ss);
  for (int k = 0; k < 2; ++k) {
    for (int i = 0; i < 8; ++i) { b[2 * i] = vzip1q_u8(a[i], a[i + 8]); b[2 * i + 1] = vzip2q_u8(a[i], a[i + 8]); }
    for (int i = 0; i < 8; ++i) { a[2 * i] = vzip1q_u8(b[i], b[i + 8]); a[2 * i + 1] = vzip2q_u8(b[i], b[i + 8]); }
  }
  for (int i = 0; i < 16; ++i) vst1q_u8(d + i * ds, a[i]);
}
static void w_k(uint8_t *rows, uint8_t *w, int n, int back) {    // cache rows [0, n) of a block (n % 32 == 0) <-> K weights
  for (int nt = 0; nt < n / 32; ++nt) for (int kt = 0; kt < 8; ++kt) for (int h = 0; h < 2; ++h) {
    uint8_t *t = w + (((size_t)(nt % BR) * 8 + kt) * 16 + nt / BR) * 512 + h * 16, *s = rows + ((size_t)nt * 32 + h * 16) * 128 + kt * 16;
    if (back) w_tr16(t, 32, s, 128); else w_tr16(s, 128, t, 32); }
}
static void w_v(uint8_t *rows, uint8_t *w, int n, int back) {    // cache rows [0, n) of a block (n even) <-> V weights
  const uint8x16_t lo = vdupq_n_u8(15), hi = vdupq_n_u8(0xF0);
  for (int p = 0; p < n; p += 2) for (int g = 0; g < 16; g += 2) {
    uint8_t *t0 = w + (((size_t)(p >> 5) * 16 + g) * 16 + ((p & 31) >> 1)) * 16, *t1 = t0 + 256, *x = rows + (size_t)p * 128 + g * 8, *y = x + 128;
    if (!back) {
      const uint8x16_t A = vld1q_u8(x), B = vld1q_u8(y), al = vandq_u8(A, lo), ah = vshrq_n_u8(A, 4), bl = vshlq_n_u8(B, 4), bh = vandq_u8(B, hi);
      vst1q_u8(t0, vorrq_u8(vzip1q_u8(al, ah), vzip1q_u8(bl, bh))); vst1q_u8(t1, vorrq_u8(vzip2q_u8(al, ah), vzip2q_u8(bl, bh)));
    } else {
      const uint8x16_t u = vld1q_u8(t0), v = vld1q_u8(t1), e = vuzp1q_u8(u, v), o = vuzp2q_u8(u, v);
      vst1q_u8(x, vorrq_u8(vandq_u8(e, lo), vshlq_n_u8(o, 4))); vst1q_u8(y, vorrq_u8(vshrq_n_u8(e, 4), vandq_u8(o, hi)));
    } }
}
static void w_put(int il, int g, int pos, const uint8_t *kr, const uint8_t *vr, float ks, float vs) {   // one new row
  WSeg *c = g_wseg[il][pos / SEG]; const int b = pos % SEG / BL, p = pos % BL; uint8_t *K = WB(c, b, 0, g), *V = WB(c, b, 1, g);
  for (int kt = 0; kt < 8; ++kt) { uint8_t *t = K + WKB(p, kt * 16); for (int i = 0; i < 16; ++i) t[i * 32] = kr[kt * 16 + i]; dcclean(t - (p & 31), 512); }
  const uint8x16_t lo = vdupq_n_u8(15);
  for (int q = 0; q < 16; q += 2) {
    uint8_t *t0 = V + (((size_t)(p >> 5) * 16 + q) * 16 + ((p & 31) >> 1)) * 16, *t1 = t0 + 256; const uint8x16_t r = vld1q_u8(vr + q * 8), l = vandq_u8(r, lo), h = vshrq_n_u8(r, 4), x = vzip1q_u8(l, h), y = vzip2q_u8(l, h);
    if (p & 1) { vst1q_u8(t0, vorrq_u8(vandq_u8(vld1q_u8(t0), lo), vshlq_n_u8(x, 4))); vst1q_u8(t1, vorrq_u8(vandq_u8(vld1q_u8(t1), lo), vshlq_n_u8(y, 4))); }
    else { vst1q_u8(t0, vorrq_u8(vbicq_u8(vld1q_u8(t0), lo), x)); vst1q_u8(t1, vorrq_u8(vbicq_u8(vld1q_u8(t1), lo), y)); }
    dcclean(t0, 16); dcclean(t1, 16);
  }
  const size_t i = ((size_t)b * KVH + g) * BL + p; c->ks.host[i] = ks; c->vs.host[i] = vs; dcclean(c->ks.host + i, 4); dcclean(c->vs.host + i, 4);
}
static void w_get(int il, int g, int pos, uint8_t *kr, uint8_t *vr, float *ks, float *vs) {   // one row back (tests, CPU reference); kr / vr may be NULL
  WSeg *c = g_wseg[il][pos / SEG]; const int b = pos % SEG / BL, p = pos % BL; const size_t s = ((size_t)b * KVH + g) * BL + p; const uint8_t *K = WB(c, b, 0, g), *V = WB(c, b, 1, g);
  if (kr) { for (int i = 0; i < 128; ++i) kr[i] = K[WKB(p, i)]; *ks = c->ks.host[s]; }
  if (vr) { for (int i = 0; i < 128; ++i) { const uint8_t *t = V + (((size_t)(p >> 5) * 16 + (i >> 3)) * 16 + ((p & 31) >> 1)) * 16 + 2 * (i & 7); const int sh = p & 1 ? 4 : 0; vr[i] = (uint8_t)((t[0] >> sh & 15) | (t[1] >> sh & 15) << 4); } *vs = c->vs.host[s]; }
}
static void w_io(int il, int s, int k, int g, uint8_t *rows, float *sc, int n, int back) {   // rows and scales [0, n) of segment s, array k (0 = K, 1 = V) <-> weights (saved chats). rows: whole segment
  WSeg *c = g_wseg[il][s];
  for (int b = 0; b * BL < n; ++b) { const int m = n - b * BL < BL ? n - b * BL : BL, r = (m + 31) & ~31; uint8_t *x = rows + (size_t)b * BLOB; if (k) w_v(x, WB(c, b, 1, g), r, back); else w_k(x, WB(c, b, 0, g), r, back);
    float *t = (k ? c->vs : c->ks).host + ((size_t)b * KVH + g) * BL; if (back) memcpy(sc + b * BL, t, (size_t)m * 4); else memcpy(t, sc + b * BL, (size_t)m * 4); }
}
static Buf w_view(const Buf *a, size_t off, size_t n) {          // n bytes of a from a page-aligned offset, as its own device buffer (same memory)
  Buf b = *a; b.n = n; b.host = (float *)((char *)a->host + off); OK(BufferFactory_ImportBufferByFd(g_fac, g_mem, 0, a->fd, n, off, &b.buf), "ImportBufferByFd view"); OK(Buffer_MapToDevice(b.buf), "MapToDevice view"); return b;
}
static int w_load(const char *md, const char *name, WProg *w) {
  char p[1024]; size_t n; void *d; snprintf(p, sizeof p, "%s/attn_w/%s/desc.bin", md, name); if (!(w->desc = read_all(p, &w->dn))) return 0;
  snprintf(p, sizeof p, "%s/attn_w/%s/p0.bin", md, name); if (!(d = read_all(p, &n))) return 0; w->p0 = buf_new(n, d); free(d);
  snprintf(p, sizeof p, "%s/attn_w/%s/p2.bin", md, name); if ((d = read_all(p, &n))) { w->p2 = buf_new(n, d); free(d); } return 1;
}
static void *w_bind(WProg *w, int i, void *p1) {                 // pool entry i with weights p1
  if (!w->g[i]) { void *bp[3] = { w->p0.buf, p1, w->p2.buf }; OK(VirtualDevice_RegisterGraphWithExternalParameter(g_vdev, w->desc, w->dn, 0, 0, 1, 0, bp, w->p2.buf ? 3 : 2, &w->g[i]), "register attention program"); g_wreg++; }
  else if (w->cur[i] != p1) OK(Graph_SetExternalParameter(w->g[i], 1, p1), "attention weights");
  w->cur[i] = p1; return w->g[i];
}
static int w_init(const char *md) {                              // 1 = the programs are there (BN_W=0: keep the old ones)
  if ((getenv("BN_W") && !atoi(getenv("BN_W"))) || SEG != NB * BL) return 0;
  if (!w_load(md, "L1", &g_wL[0]) || !w_load(md, "L4", &g_wL[1]) || !w_load(md, "N1", &g_wN[0]) || !w_load(md, "N4", &g_wN[1])) return 0;
  for (int t = 0; t < 2; ++t) { const size_t c = (size_t)(t ? MAXB : 1) * BL; g_wzero[t] = buf_new(c * 4, NULL); for (int s = 0; s < 2; ++s) { g_wmask[t][s] = buf_new(c * 4, NULL); for (size_t i = 0; i < c; ++i) g_wmask[t][s].host[i] = -30000.0f; OK(Buffer_FlushCache(g_wmask[t][s].buf), "wmask"); } }
  return g_w = 1;
}
static WSeg *w_new(void) {                                       // buffers of one segment of one layer
  WSeg *c = calloc(1, sizeof *c); c->w = buf_new((size_t)2 * KVH * NB * BLOB, NULL); c->ks = buf_new((size_t)SEG * KVH * 4, NULL); c->vs = buf_new((size_t)SEG * KVH * 4, NULL); return c;
}
static Buf *w_mask(int tv, int gb, int S, int pos0, int nb) {    // block with first position S: per token, rows < its own position + 1. Two buffers (a chunk can straddle one block border)
  if (pos0 + 1 >= S + BL) return &g_wzero[tv];
  const int sl = gb & 1, T = tv ? MAXB : 1; Buf *m = &g_wmask[tv][sl];
  for (int t = 0; t < T; ++t) { const int e = pos0 + (t < nb ? t : nb - 1) + 1 - S, w = e < 0 ? 0 : e > BL ? BL : e, old = g_wlen[tv][sl][t]; float *r = m->host + (size_t)t * BL;
    if (w > old) { for (int j = old; j < w; ++j) r[j] = 0; dcclean(r + old, (size_t)(w - old) * 4); } else if (w < old) { for (int j = w; j < old; ++j) r[j] = -30000.0f; dcclean(r + w, (size_t)(old - w) * 4); }
    g_wlen[tv][sl][t] = w; }
  return m;
}
static float g_aoc[2][KVH * MAXQ * AHD]; static int g_npuatt_calls;
// g_aq[tv] x cache rows [0, pos0 + nb): whole segments by L*, the newest segment block by block by N*; all queued, then merged per kv head and query
static const float *natt_compute_w(int il, int tv, int pos0, int nb) {
  static Buf oL[2][MAXSEG], mL[2][MAXSEG], oN[2][NB + 1], mN[2][NB + 1]; static struct { const float *o, *ml; } u[MAXSEG * NB]; static float W[MAXSEG * NB];
  const int R = (tv ? MAXB : 1) * GQ, n = pos0 + nb, ns = (n + SEG - 1) / SEG, nq = nb * GQ; const size_t qb = (size_t)R * AHD * 4; int nu = 0, nl = 0, nn = 0; const double t0 = now_ms(); q_drain();   // nothing in flight: the pool can be rebound
  dcclean(g_aq[tv].host, KVH * qb);
  for (int s = 0; s < ns; ++s) { WSeg *c = g_wseg[il][s]; const int S = s * SEG;
    if (pos0 + 1 >= S + SEG) {
      if (!oL[tv][nl].buf) { oL[tv][nl] = buf_new(NB * KVH * qb, NULL); mL[tv][nl] = buf_new((size_t)NB * KVH * R * 8, NULL); }
      Buf *in[3] = { &g_aq[tv], &c->ks, &c->vs }, *out[2] = { &oL[tv][nl], &mL[tv][nl] }; __asm__ volatile("dsb sy" ::: "memory"); npu_run_io(w_bind(&g_wL[tv], nl, c->w.buf), in, 3, out, 2); g_wcalls[0]++; g_npuatt_calls++;
      for (int b = 0; b < NB; ++b, ++nu) { u[nu].o = out[0]->host + (size_t)b * KVH * R * AHD; u[nu].ml = out[1]->host + (size_t)b * KVH * R * 2; }
      ++nl; continue;
    }
    for (int b = 0; b < NB && S + b * BL < n; ++b, ++nu, ++nn) {
      if (!c->wb[b].buf) { const size_t sb = (size_t)KVH * BL * 4; c->wb[b] = w_view(&c->w, (size_t)b * 2 * KVH * BLOB, (size_t)2 * KVH * BLOB); c->ksb[b] = w_view(&c->ks, b * sb, sb); c->vsb[b] = w_view(&c->vs, b * sb, sb); }
      if (!oN[tv][nn].buf) { oN[tv][nn] = buf_new(KVH * qb, NULL); mN[tv][nn] = buf_new((size_t)KVH * R * 8, NULL); }
      Buf *in[4] = { &g_aq[tv], &c->ksb[b], &c->vsb[b], w_mask(tv, s * NB + b, S + b * BL, pos0, nb) }, *out[2] = { &oN[tv][nn], &mN[tv][nn] }; __asm__ volatile("dsb sy" ::: "memory"); npu_run_io(w_bind(&g_wN[tv], nn, c->wb[b].buf), in, 4, out, 2); g_wcalls[1]++; g_npuatt_calls++;
      u[nu].o = out[0]->host; u[nu].ml = out[1]->host;
    }
  }
  q_drain(); for (int i = 0; i < nl; ++i) { INV(oL[tv][i].buf, "inval oL"); INV(mL[tv][i].buf, "inval mL"); } for (int i = 0; i < nn; ++i) { INV(oN[tv][i].buf, "inval oN"); INV(mN[tv][i].buf, "inval mN"); }
  const double t1 = now_ms(); g_npuatt_ms += t1 - t0; g_wunits += (long)nu * KVH * nq;
  for (int j = 0; j < KVH; ++j) for (int q = 0; q < nq; ++q) {
    const int r = j * R + q; float M = -INFINITY, L = 0, *d = g_aoc[tv] + (size_t)r * AHD; int first = 1; for (int i = 0; i < nu; ++i) if (u[i].ml[2 * r] > M) M = u[i].ml[2 * r];
    for (int i = 0; i < nu; ++i) { const float x = u[i].ml[2 * r] - M; if (x > -25.0f) { W[i] = expf(x); L += W[i] * u[i].ml[2 * r + 1]; } else W[i] = 0; }   // below -25: at most 4096 e^-25 = 6e-8 of the sum, under float precision. A row that sees nothing in a block (chunk across a block border) comes back with sum = inf: never multiply it
    const float inv = 1.0f / L;
    for (int i = 0; i < nu; ++i) { if (W[i] == 0) { g_wskip++; continue; } const float w = W[i] * inv, *o = u[i].o + (size_t)r * AHD; if (first) { for (int k = 0; k < AHD; ++k) d[k] = o[k] * w; first = 0; } else for (int k = 0; k < AHD; ++k) d[k] += o[k] * w; }
  }
  g_wmerge_ms += now_ms() - t1; return g_aoc[tv];
}
// BN_W_STRESS=<segments>: every program of every layer and block registered and run once (what a chat that grew to that length holds), then the memory left
static int natt_reserve(int npos);
static int w_stress(int nseg) {
  if (!g_w || !natt_reserve(nseg * SEG)) return 1; const long m0 = mem_avail_mb(); double t = now_ms(), worst = 0; int k = 0; const int q = g_q; g_q = 0;
  for (int s = 0; s < nseg; ++s) for (int il = 0; il < NL; ++il) if (is_attn(il)) for (int tv = 0; tv < 2; ++tv) for (int b = 0; b <= NB; ++b) {
    const double t1 = now_ms(); natt_compute_w(il, tv, b < NB ? s * SEG + b * BL + 7 : (s + 1) * SEG - 1 + (tv ? 0 : 0), 1); ++k; if (now_ms() - t1 > worst) worst = now_ms() - t1; }
  printf("stress: %d segments, %d programs registered, %d calls in %.0f ms (worst call with registration %.1f ms), MemAvailable %ld -> %ld MB, dma-buf %.0f MB\n", nseg, g_wreg, k, now_ms() - t, worst, m0, mem_avail_mb(), g_dma / 1e6); g_q = q; return 0;
}
