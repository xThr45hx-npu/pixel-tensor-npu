// g4_matmul.c — see g4_matmul.h. Weights: each row of W is rotated (block Hadamard with fixed signs, so that no single value sticks out), rounded to 4 bit
// with a scale of its own and written where the ready program expects it. x gets the same rotation, y is multiplied by the scales. Same scheme as ggml/.
// The ready programs are wide. A matrix that is much smaller is poured in several times along the diagonal: every copy then takes its own rows of x, so one
// call does copies x 16 rows instead of 16.
#include "g4_matmul.h"
#include "g4_shared.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { int n, k, rows, c; char path[1024]; uint8_t *img; size_t len, po, ps; uint32_t *base, *cls, *off; } tpl;   // one ready program; img and tables are read on first use
static tpl T[32]; static int nt; static char tdir[900];
static float *signs; static int signs_k;

static uint8_t *slurp(const char *p, size_t *n) { FILE *f = fopen(p, "rb"); if (!f) return NULL; fseek(f, 0, SEEK_END); long l = ftell(f); rewind(f); uint8_t *b = l > 0 ? malloc((size_t)l) : NULL; if (b && fread(b, 1, (size_t)l, f) != (size_t)l) { free(b); b = NULL; } fclose(f); *n = (size_t)l; return b; }
static int manifest(const char *dir) {   // lines "i4 N K name [rows]"
  if (nt && !strcmp(dir, tdir)) return nt;
  if (nt) return g4p_fail("one kernels folder per process, %s is in use", tdir);
  char p[1024], l[300]; snprintf(p, sizeof p, "%s/manifest.txt", dir); FILE *f = fopen(p, "r"); if (!f) return g4p_fail("no kernels: cannot read %s", p);
  while (fgets(l, sizeof l, f) && nt < 32) { tpl t = { .rows = 1 }; char nm[200]; if (sscanf(l, "i4 %d %d %199s %d", &t.n, &t.k, nm, &t.rows) >= 3 && t.n > 0 && t.k > 0 && t.rows > 0) { snprintf(t.path, sizeof t.path, "%s/%s", dir, nm); T[nt++] = t; } }
  fclose(f); snprintf(tdir, sizeof tdir, "%s", dir); return nt ? nt : g4p_fail("no i4 programs in %s", p);
}
static int ready(tpl *t) {   // read program and layout: int32 N, K, C, uint32 base[N], cls[N], off[C*K]; 4-bit value e of the weights = base[n] + off[cls[n]][k]
  if (t->img) return 0;
  char p[1040]; size_t nl = 0; snprintf(p, sizeof p, "%s.dgc0", t->path); uint8_t *g = slurp(p, &t->len); snprintf(p, sizeof p, "%s.lay", t->path); uint32_t *l = (uint32_t *)slurp(p, &nl);
  g4_info *I = malloc(sizeof *I); char e[256] = ""; int ok = g && l && I && nl >= 12 && l[0] == (uint32_t)t->n && l[1] == (uint32_t)t->k && l[2] > 0 && nl == 12 + 8 * (size_t)t->n + 4 * (size_t)l[2] * (size_t)t->k && !g4_parse(g, t->len, I, e, sizeof e);
  if (ok) {
    for (int i = 0; i < I->nseg; i++) if (!I->seg[i].scratch && strstr(I->seg[i].name, "params")) { t->po = I->wrapper + I->seg[i].off; t->ps = I->seg[i].size; }
    ok = t->ps && I->nin == 1 && I->nout == 1 && I->in[0].size == 4u * (uint32_t)t->k * (uint32_t)t->rows && I->out[0].size == 4u * (uint32_t)t->n * (uint32_t)t->rows;
    t->c = (int)l[2]; t->base = l + 3; t->cls = t->base + t->n; t->off = t->cls + t->n; uint32_t mo = 0; for (size_t i = 0; i < (size_t)t->c * (size_t)t->k; i++) if (t->off[i] > mo) mo = t->off[i];
    for (int n = 0; n < t->n && ok; n++) ok = t->cls[n] < (uint32_t)t->c && ((uint64_t)t->base[n] + mo) / 2 < t->ps;
  }
  free(I); if (!ok) { free(g); free(l); t->base = NULL; return g4p_fail("kernel %s does not fit its layout file %s", t->path, e); }
  t->img = g; return 0;
}

// ---- rotation: R = blockdiag(H) diag(signs) / sqrt(K), K a power of two times something; the same for weights and inputs
static int need_signs(int k) {
  if (signs_k >= k) return 0;
  float *s = malloc(sizeof *s * (size_t)k); if (!s) return g4p_fail("out of memory");
  uint32_t x = 0x9E3779B9u; for (int i = 0; i < k; i++) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; s[i] = x & 1 ? 1.f : -1.f; }
  free(signs); signs = s; signs_k = k; return 0;
}
static void rotate(float *v, int k) {
  int b = 1; while (b * 2 <= k && k % (b * 2) == 0) b *= 2;
  const float sc = 1.f / sqrtf((float)b); for (int i = 0; i < k; i++) v[i] *= signs[i] * sc;
  for (float *u = v; u < v + k; u += b) for (int h = 1; h < b; h <<= 1) for (int a = 0; a < b; a += 2 * h) for (int j = a; j < a + h; j++) { float p = u[j], q = u[j + h]; u[j] = p + q; u[j + h] = p - q; }
}
static float round4(const float *w, int k, int8_t *q, int whole) {   // scale with the smallest squared error out of 16; whole: nothing is cut off (a second program follows)
  float m = 0; for (int i = 0; i < k; i++) if (fabsf(w[i]) > m) m = fabsf(w[i]);
  if (m == 0) { memset(q, 0, (size_t)k); return 0; }
  float bs = 0, be = INFINITY;
  for (int c = 0; c < (whole ? 1 : 16); c++) { const float s = (1.f - 0.03f * (float)c) * m / 7.f, inv = 1.f / s; float e = 0; for (int i = 0; i < k; i++) { float v = nearbyintf(w[i] * inv); v = v > 7 ? 7 : v < -8 ? -8 : v; v = w[i] - s * v; e += v * v; } if (e < be) { be = e; bs = s; } }
  for (int i = 0; i < k; i++) { float v = nearbyintf(w[i] / bs); q[i] = (int8_t)(v > 7 ? 7 : v < -8 ? -8 : v); }
  return bs;
}

// ---------------------------------------------------------------- one matrix: a grid of programs, rows of W in steps of the program's N, columns in steps of its K
#define DEPTH 4
#define ROWS 64   // rows per run the choice of the program is made for
typedef struct { int n0, k0, n, k; tpl *t; g4_model *m; float *scale; } tile;
struct g4mm { int n, k, nt, rows, ks, kp, copies, kc; tile *t; g4_buf *in[DEPTH], *out[DEPTH]; g4_buf *vin, *vout; int64_t *seq; };   // ks column steps of kp; every tile has its own part of the output buffer; copies of the matrix, each with kc inputs of the program
static int block(int k) { int b = 64; while (b < k) b *= 2; return b; }   // inputs one copy takes: a power of two, so that the rotation stays inside the copy
static int fit(const tpl *t, int n, int k) { int a = t->n / n, b = t->k / (k <= t->k ? block(k) : k); return a < b ? a : b; }   // copies of an n x k matrix in one program
static tpl *pick(int n, int k, int rows) {   // the program with the least work for this many rows; for a matrix too big for all of them the biggest one
  tpl *b = NULL, *g = NULL; double bc = INFINITY;
  for (int i = 0; i < nt; i++) {
    tpl *t = &T[i]; if (t->rows > 1 && (!g || (long)t->n * t->k > (long)g->n * g->k)) g = t;
    if (t->n < n || t->k < k) continue;
    const int c = fit(t, n, k) > 1 ? fit(t, n, k) : 1; const double call = 0.15 + (double)t->n * t->k * 3.5e-8 + (double)t->n * t->k * t->rows * 2.5e-9, cost = call * ceil((double)rows / (c * t->rows));   // ms, measured roughly
    if (cost < bc) { bc = cost; b = t; }
  }
  return b ? b : g;
}
int g4mm_fits(const char *dir, int n, int k) {
  g4p_lock(); int c = 0; if (manifest(dir) > 0) { int kp = 0; for (int i = 0; i < nt; i++) if (T[i].k >= k && (!kp || T[i].k < kp)) kp = T[i].k; if (!kp) kp = 2048; tpl *t = pick(n, kp < k ? kp : k, ROWS); if (t) c = ((n + t->n - 1) / t->n) * ((k + t->k - 1) / t->k); } g4p_unlock(); return c;
}
static void freemm(g4mm *m) {   // with the lock held
  g4_dev *d = g4p_device(); for (int i = 0; i < m->nt; i++) { if (m->t[i].m) g4_unload(d, m->t[i].m); free(m->t[i].scale); }
  for (int s = 0; s < DEPTH; s++) { g4_buf_free(d, m->in[s]); g4_buf_free(d, m->out[s]); }
  free(m->t); free(m->vin); free(m->vout); free(m->seq); free(m); g4p_drop();
}
void g4mm_free(g4mm *m) { if (m) { g4p_lock(); freemm(m); g4p_unlock(); } }
g4mm *g4mm_new(const char *dir, const float *w, int n, int k, int passes) {
  g4_dev *d = g4p_hold(); if (!d) return NULL;
  g4mm *m = calloc(1, sizeof *m); float *row = NULL; int8_t *q = NULL; uint8_t *img = NULL; if (!m) { g4p_drop(); g4p_unlock(); g4p_fail("out of memory"); return NULL; }
  passes = passes > 1 ? 2 : 1; if (manifest(dir) <= 0) goto fail;
  tpl *t = pick(n, k, ROWS); if (!t) { g4p_fail("no program for %d x %d", n, k); goto fail; }
  m->n = n; m->k = k; m->kp = t->k; m->copies = t->n >= n && t->k >= k && fit(t, n, k) > 1 ? fit(t, n, k) : 1; m->kc = m->copies > 1 ? block(k) : t->k; m->rows = t->rows * m->copies; m->ks = (k + t->k - 1) / t->k; const int ns = (n + t->n - 1) / t->n; m->t = calloc((size_t)(ns * m->ks * passes), sizeof(tile)); if (!m->t) { g4p_fail("out of memory"); goto fail; }
  if (ready(t) || need_signs(t->k)) goto fail;
  row = malloc(sizeof *row * (size_t)t->k); q = malloc((size_t)t->k); img = malloc(t->len); float *rest = passes > 1 ? malloc(sizeof *rest * (size_t)t->k * (size_t)t->n) : NULL;
  if (!row || !q || !img || (passes > 1 && !rest)) { free(rest); g4p_fail("out of memory"); goto fail; }
  for (int a = 0; a < ns; a++) for (int c = 0; c < m->ks; c++) for (int p = 0; p < passes; p++) {
    tile *z = &m->t[m->nt++]; z->t = t; z->n0 = a * t->n; z->k0 = c * t->k; z->n = n - z->n0 < t->n ? n - z->n0 : t->n; z->k = k - z->k0 < t->k ? k - z->k0 : t->k;
    z->scale = calloc((size_t)t->n, sizeof(float)); if (!z->scale) { free(rest); g4p_fail("out of memory"); goto fail; }
    memcpy(img, t->img, t->len); uint8_t *P = img + t->po; memset(P, 0x88, t->ps);
    for (int r = 0; r < z->n; r++) {
      const int kc = m->kc;   // with copies only this many inputs belong to a row
      if (p) memcpy(row, rest + (size_t)r * (size_t)t->k, sizeof *row * (size_t)kc);
      else { memset(row, 0, sizeof *row * (size_t)kc); memcpy(row, w + (size_t)(z->n0 + r) * (size_t)k + z->k0, sizeof *row * (size_t)z->k); rotate(row, kc); }
      const float s = z->scale[r] = round4(row, kc, q, passes > 1 && !p);
      if (rest && !p) for (int i = 0; i < kc; i++) rest[(size_t)r * (size_t)t->k + (size_t)i] = row[i] - s * (float)q[i];
      for (int c2 = 0; c2 < m->copies; c2++) {
        const int rr = c2 * n + r; const uint32_t *off = t->off + (size_t)t->cls[rr] * (size_t)t->k + (size_t)c2 * (size_t)kc;
        for (int i = 0; i < kc; i++) { const uint32_t e = t->base[rr] + off[i]; const uint8_t u = (uint8_t)(q[i] + 8); P[e >> 1] = e & 1 ? (uint8_t)((P[e >> 1] & 0x0f) | u << 4) : (uint8_t)((P[e >> 1] & 0xf0) | u); }
      }
    }
    if (!(z->m = g4_load(d, img, t->len))) { free(rest); g4p_fail("%s", g4_last_error(d)); goto fail; }
  }
  free(rest);
  const size_t ib = 4 * (size_t)t->k * (size_t)t->rows, ob = 4 * (size_t)t->n * (size_t)t->rows;
  for (int s = 0; s < DEPTH; s++) if (!(m->in[s] = g4_alloc(d, ib * (size_t)m->ks)) || !(m->out[s] = g4_alloc(d, ob * (size_t)m->nt))) { g4p_fail("%s", g4_last_error(d)); goto fail; }
  m->vin = calloc((size_t)(DEPTH * m->ks), sizeof(g4_buf)); m->vout = calloc((size_t)(DEPTH * m->nt), sizeof(g4_buf)); m->seq = calloc((size_t)(DEPTH * m->nt), sizeof *m->seq); if (!m->vin || !m->vout || !m->seq) { g4p_fail("out of memory"); goto fail; }
  for (int s = 0; s < DEPTH; s++) { for (int c = 0; c < m->ks; c++) if (g4_view(d, m->in[s], ib * (size_t)c, ib, &m->vin[s * m->ks + c])) { g4p_fail("%s", g4_last_error(d)); goto fail; }
    for (int i = 0; i < m->nt; i++) if (g4_view(d, m->out[s], ob * (size_t)i, ob, &m->vout[s * m->nt + i])) { g4p_fail("%s", g4_last_error(d)); goto fail; } }
  free(row); free(q); free(img); g4p_unlock(); return m;
fail:
  free(row); free(q); free(img); freemm(m); g4p_unlock(); return NULL;
}
int g4mm_run(g4mm *m, const float *x, int rows, float *y) {
  g4p_lock(); g4_dev *d = g4p_device(); tpl *t = m->t[0].t; int rc = 0; const int R = m->rows;
  memset(y, 0, sizeof *y * (size_t)rows * (size_t)m->n);
  for (int c = 0; c * R < rows + DEPTH * R && !rc; c++) {   // chunk c goes out while the ones before it run; a slot is collected before it is used again
    const int s = c % DEPTH, old = c - DEPTH;
    if (old >= 0 && old * R < rows) {
      const int r0 = old * R, nr = rows - r0 < R ? rows - r0 : R; for (int i = 0; i < m->nt && !rc; i++) if (g4_wait(d, m->seq[s * m->nt + i])) rc = g4p_fail("%s", g4_last_error(d));
      if (rc) break;
      g4_invalidate(m->out[s]);
      for (int i = 0; i < m->nt; i++) { const tile *z = &m->t[i]; const float *o = (const float *)m->out[s]->host + (size_t)i * (size_t)t->n * (size_t)t->rows; for (int r = 0; r < nr; r++) { float *yy = y + (size_t)(r0 + r) * (size_t)m->n + z->n0; const float *oo = o + (size_t)(r / m->copies) * (size_t)t->n + (size_t)(r % m->copies) * (size_t)m->n; for (int j = 0; j < z->n; j++) yy[j] += z->scale[j] * oo[j]; } }
    }
    if (c * R >= rows) continue;
    const int r0 = c * R, nr = rows - r0 < R ? rows - r0 : R; float *in = m->in[s]->host;
    if (m->copies > 1) for (int r = 0; r < R; r++) {   // row r: copy r % copies of the program's row r / copies
      float *v = in + (size_t)(r / m->copies) * (size_t)t->k + (size_t)(r % m->copies) * (size_t)m->kc; memset(v, 0, sizeof *v * (size_t)m->kc);
      if (r < nr) { memcpy(v, x + (size_t)(r0 + r) * (size_t)m->k, sizeof *v * (size_t)m->k); rotate(v, m->kc); }
    } else for (int kc = 0; kc < m->ks; kc++) for (int r = 0; r < R; r++) {
      float *v = in + ((size_t)kc * (size_t)R + (size_t)r) * (size_t)t->k; const int k0 = kc * t->k, kn = m->k - k0 < t->k ? m->k - k0 : t->k;
      memset(v, 0, sizeof *v * (size_t)t->k); if (r < nr) { memcpy(v, x + (size_t)(r0 + r) * (size_t)m->k + k0, sizeof *v * (size_t)kn); rotate(v, t->k); }
    }
    g4_flush_range(m->in[s], 0, m->in[s]->size);
    for (int i = 0; i < m->nt; i++) { g4_buf *a = &m->vin[s * m->ks + m->t[i].k0 / t->k], *b = &m->vout[s * m->nt + i]; if ((m->seq[s * m->nt + i] = g4_submit_run(d, m->t[i].m, &a, &b)) < 0) { rc = g4p_fail("%s", g4_last_error(d)); break; } }
  }
  if (rc) g4_wait_all(d);
  g4p_unlock(); return rc;
}
