// gemma3 — Gemma 3 1B chat on the Tensor G4 NPU, from the G4 AOT .litertlm of litert-community/Gemma3-1B-IT-Tensor-NPU.
//
// The bundle holds three tflites: the TPU one (prefill_128 and decode, each a single edgetpu op, run by libnpu_g4),
// the embedder (an int8 lookup table) and the helpers (RoPE, masks, KV-cache update). The helpers are a few lines of
// arithmetic, done here on the CPU; the tokenizer is common/spm_bpe.c (hf2spm.py makes its model from the bundle).
//
// Prefill runs the prompt but its last token 128 at a time; decode runs one token and returns the logits. Both read
// the same KV cache buffers (52 = 26 layers x K, V; K is [4096][256], V [256][4096]) and return the new tokens' K/V
// rows, which are written into the cache here.
//
// usage: gemma3 MODEL.litertlm TOKENIZER.spm [-p PROMPT] [-n MAX_TOKENS] [-t TEMP] [-k TOP_K] [-P TOP_P] [-s SEED] [-v]
//        -t, -k, -P: default = what the bundle's metadata says, else 1.0, 64, 0.95 as in Google's Gemma files; -t 0 = always the likeliest word
//        without -p: chat, one user turn per line of stdin
#include "g4_tflite.h"
#include "spm_bpe.h"

#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define CTX 4096        // KV cache positions
#define BLK 128         // prefill block
#define WINDOW 512      // local (sliding-window) attention span
#define MASKED -100.f   // what the helpers put in blocked mask entries
#define DIM 1152
#define HEAD 256

enum { EMB, MASK_G, MASK_L, COS, SIN, LCOS, LSIN, LOGITS, NROLE };
static const char *const role_name[NROLE] = {"embeddings", "mask_global", "mask_local", "pos_emb_cos", "pos_emb_sin",
                                              "pos_emb_local_cos", "pos_emb_local_sin", "logits"};
typedef struct {
  g4_model *m; const g4_info *info;
  g4_buf *in[G4_MAX_IO], *out[G4_MAX_IO];
  float *io[NROLE];                       // inputs/outputs by role
  g4_buf *rb[NROLE];
  float *slice_k[64], *slice_v[64];       // per layer
  g4_buf *sb[128]; int nsb;               // the K/V slice outputs
} prog;

static g4_dev *D;
static g4_buf *KC[64], *VC[64];           // KV cache per layer
static int L;                             // layers
static prog P[2];                         // prefill, decode
static const int8_t *emb_q; static const float *emb_s; static int vocab, emb_bits = 8;   // int8 or packed int4 (low nibble first)
static double inv_g[HEAD / 2], inv_l[HEAD / 2];
static int verbose;

static const char *strip(const char *n, const char *pfx) { size_t k = strlen(pfx); return strncmp(n, pfx, k) ? n : n + k; }

// map a program's tensors: KV cache inputs onto the shared buffers, the rest by role or layer
static int bind(prog *p, const char *pfx) {
  const g4_info *I = p->info;
  for (int k = 0; k < I->nin; k++) {
    const char *n = strip(I->in[k].name, pfx); int l;
    if (sscanf(n, "kv_cache_k_%d", &l) == 1 || sscanf(n, "kv_cache_v_%d", &l) == 1) {
      if (l < 0 || l >= 64) return -1;
      g4_buf **c = n[9] == 'k' ? &KC[l] : &VC[l];
      if (*c && (*c)->size != I->in[k].size) { fprintf(stderr, "%s: cache size differs between prefill and decode\n", n); return -1; }
      if (!*c && !(*c = g4_alloc_uncached(D, I->in[k].size))) return -1;
      if (l >= L) L = l + 1;
      p->in[k] = *c; continue;
    }
    if (!(p->in[k] = g4_alloc(D, I->in[k].size))) return -1;
    for (int r = 0; r < NROLE; r++) if (!strcmp(n, role_name[r])) { p->io[r] = p->in[k]->host; p->rb[r] = p->in[k]; }
  }
  for (int k = 0; k < I->nout; k++) {
    if (!(p->out[k] = g4_alloc(D, I->out[k].size))) return -1;
    char n[64]; snprintf(n, sizeof n, "%s", strip(I->out[k].name, pfx));
    char *o = strstr(n, "_output"); if (o) *o = 0;
    int l;
    if (sscanf(n, "kv_slice_k_%d", &l) == 1 && l < 64) p->slice_k[l] = p->out[k]->host;
    else if (sscanf(n, "kv_slice_v_%d", &l) == 1 && l < 64) p->slice_v[l] = p->out[k]->host;
    else for (int r = 0; r < NROLE; r++) if (!strcmp(n, role_name[r])) { p->io[r] = p->out[k]->host; p->rb[r] = p->out[k]; }
    if (strncmp(n, "kv_slice_", 9) == 0 && p->nsb < 128) p->sb[p->nsb++] = p->out[k];
  }
  for (int r = 0; r < LOGITS; r++) if (!p->io[r]) { fprintf(stderr, "%s: no %s input\n", pfx, role_name[r]); return -1; }
  return 0;
}

static void embed(float *dst, int tok) {
  if (tok < 0 || tok >= vocab) { fprintf(stderr, "word %d is not in the model's table of %d: wrong tokenizer file?\n", tok, vocab); exit(1); }
  float s = emb_s[tok] * sqrtf((float)DIM);
  if (emb_bits == 4) {
    const uint8_t *b = (const uint8_t *)emb_q + (size_t)tok * (DIM / 2);
    for (int i = 0; i < DIM; i++) dst[i] = ((int)((b[i >> 1] >> ((i & 1) * 4)) & 15) ^ 8) * s - 8 * s;
    return;
  }
  const int8_t *q = emb_q + (size_t)tok * DIM;
  for (int i = 0; i < DIM; i++) dst[i] = q[i] * s;
}

static void rope(prog *p, int row, int pos) {
  float *c = p->io[COS] + row * HEAD, *s = p->io[SIN] + row * HEAD, *lc = p->io[LCOS] + row * HEAD, *ls = p->io[LSIN] + row * HEAD;
  for (int i = 0; i < HEAD / 2; i++) {
    double a = pos * inv_g[i], b = pos * inv_l[i];
    c[i] = c[i + HEAD / 2] = (float)cos(a); s[i] = s[i + HEAD / 2] = (float)sin(a);
    lc[i] = lc[i + HEAD / 2] = (float)cos(b); ls[i] = ls[i + HEAD / 2] = (float)sin(b);
  }
}

// mask rows for the queries at POS..POS+N-1 (WIDTH = CTX + block): the cache before POS, and the block causally
static void mask(prog *p, int pos, int n, int rows) {
  int w = CTX + rows;
  for (int r = 0; r < rows; r++) {
    float *g = p->io[MASK_G] + (size_t)r * w, *l = p->io[MASK_L] + (size_t)r * w; int q = pos + r, lo = q - (WINDOW - 1);
    for (int j = 0; j < CTX; j++) { g[j] = j < pos ? 0.f : MASKED; l[j] = j < pos && j >= lo ? 0.f : MASKED; }
    for (int j = 0; j < rows; j++) g[CTX + j] = l[CTX + j] = r < n && j <= r ? 0.f : MASKED;
  }
}

// write the K/V rows of the block's first N tokens (block width ROWS) into the cache at POS. The cache is float or int8 (told
// by its size); int8 rows are copied as they are, since a layer's rows and cache share one scale.
static int cache_update(prog *p, int pos, int n, int rows) {
  for (int l = 0; l < L; l++) {
    if (!p->slice_k[l] || !p->slice_v[l]) continue;
    size_t ek = KC[l]->size / ((size_t)CTX * HEAD), ev = VC[l]->size / ((size_t)CTX * HEAD);
    if ((ek != 1 && ek != 4) || (ev != 1 && ev != 4)) { fprintf(stderr, "layer %d: cache of %zu / %zu bytes per value\n", l, ek, ev); return -1; }
    uint8_t *k = KC[l]->host, *v = VC[l]->host; const uint8_t *sk = (const uint8_t *)p->slice_k[l], *sv = (const uint8_t *)p->slice_v[l];
    memcpy(k + ek * pos * HEAD, sk, ek * HEAD * n);
    g4_flush_range(KC[l], ek * pos * HEAD, ek * HEAD * n);
    for (int d = 0; d < HEAD; d++) {
      memcpy(v + ev * ((size_t)d * CTX + pos), sv + ev * ((size_t)d * rows), ev * n);
      g4_flush_range(VC[l], ev * ((size_t)d * CTX + pos), ev * n);
    }
  }
  return 0;
}

// Where the NPU does not snoop the CPU's caches (the vendor driver's cached dma-bufs), what the CPU wrote must be
// cleaned out to memory before a run and what the NPU wrote invalidated before the CPU reads it.
static double t_tpu;
static int run(prog *p) {
  for (int r = 0; r < LOGITS; r++) g4_flush(p->rb[r]);
  double t0 = g4_now_ms(); int r = g4_run(D, p->m, p->in, p->out); t_tpu += g4_now_ms() - t0;
  for (int i = 0; i < p->nsb; i++) g4_invalidate(p->sb[i]);
  if (p->rb[LOGITS]) g4_invalidate(p->rb[LOGITS]);
  if (r) { fprintf(stderr, "run: %s\n", g4_last_error(D)); return -1; }
  return 0;
}

static double t_pre, t_dec; static int n_pre, n_dec;

// feed TOK[0..N-1] at *POS; the last one through decode. Returns the logits for what follows.
static const float *feed(const int32_t *tok, int n, int *pos) {
  double t0 = g4_now_ms();
  for (int done = 0; done < n - 1; ) {
    int k = n - 1 - done; if (k > BLK) k = BLK;
    prog *p = &P[0];
    for (int i = 0; i < BLK; i++) { embed(p->io[EMB] + (size_t)i * DIM, i < k ? tok[done + i] : 0); rope(p, i, *pos + i); }
    mask(p, *pos, k, BLK);
    if (run(p)) return NULL;
    if (cache_update(p, *pos, k, BLK)) return NULL;
    *pos += k; done += k;
  }
  double t1 = g4_now_ms(); if (n > 1) { t_pre += t1 - t0; n_pre += n - 1; }
  prog *p = &P[1];
  embed(p->io[EMB], tok[n - 1]); rope(p, 0, *pos); mask(p, *pos, 1, 1);
  if (run(p)) return NULL;
  if (cache_update(p, *pos, 1, 1)) return NULL;
  ++*pos;
  if (n > 1) t_pre += g4_now_ms() - t1; else { t_dec += g4_now_ms() - t1; n_dec++; }
  return p->io[LOGITS];
}

static float temp = 1.0f, topp = 0.95f; static int topk = 64;
// The bundle's own sampling settings: LlmMetadata.sampler_params { type, k, p, temperature } in the section of type 5. The file is not trusted.
static uint32_t rd32(const uint8_t *f, size_t n, size_t o) { uint32_t v = 0; if (n >= 4 && o <= n - 4) memcpy(&v, f + o, 4); return v; }
static size_t fbf(const uint8_t *f, size_t n, size_t t, int i) {   // offset of FlatBuffer table T's field I, 0 if absent
  size_t vt = t - (int32_t)rd32(f, n, t); if (vt >= n || (uint32_t)(4 + 2 * i) >= (rd32(f, n, vt) & 0xffff)) return 0;
  uint32_t o = rd32(f, n, vt + 4 + 2 * i) & 0xffff; return o ? t + o : 0;
}
static int varint(const uint8_t *b, size_t n, size_t *i, uint64_t *v) { *v = 0; for (int s = 0; *i < n && s < 64; s += 7) { uint8_t c = b[(*i)++]; *v |= (uint64_t)(c & 127) << s; if (c < 128) return 1; } return 0; }
static int pb_next(const uint8_t *b, size_t n, size_t *i, int *field, uint64_t *v, const uint8_t **d) {   // next protobuf field: number in V, or V bytes at D
  uint64_t key; if (*i >= n || !varint(b, n, i, &key)) return 0; *field = (int)(key >> 3); *d = NULL;
  switch (key & 7) {
    case 0: return varint(b, n, i, v);
    case 2: if (!varint(b, n, i, v) || *v > n - *i) return 0; *d = b + *i; *i += *v; return 1;
    case 5: if (n - *i < 4) return 0; *v = rd32(b, n, *i); *i += 4; return 1;
    case 1: if (n - *i < 8) return 0; *v = 0; *i += 8; return 1;
    default: return 0;
  }
}
static int bundle_sampling(const uint8_t *f, size_t n) {   // 1 if the bundle has settings (then in temp, topk, topp)
  if (n < 64 || memcmp(f, "LITERTLM", 8)) return 0;
  size_t root = 32 + (size_t)rd32(f, n, 32), a = fbf(f, n, root, 1); if (!a) return 0;
  size_t v = fbf(f, n, a + rd32(f, n, a), 0); if (!v) return 0; v += rd32(f, n, v);
  uint32_t ns = rd32(f, n, v); int found = 0;
  for (uint32_t k = 0; k < ns && k < 256; k++) {
    size_t e = v + 4 + 4 * (size_t)k, t = e + rd32(f, n, e), b = fbf(f, n, t, 1), z = fbf(f, n, t, 2), y = fbf(f, n, t, 3);
    if (!b || !z || !y || y >= n || f[y] != 5) continue;
    uint64_t lo = rd32(f, n, b) | (uint64_t)rd32(f, n, b + 4) << 32, hi = rd32(f, n, z) | (uint64_t)rd32(f, n, z + 4) << 32; if (lo >= hi || hi > n) continue;
    size_t i = 0; int fi; uint64_t val; const uint8_t *d;
    while (pb_next(f + lo, hi - lo, &i, &fi, &val, &d)) if (fi == 4 && d) {
      size_t j = 0, m = val; int g; uint64_t w; const uint8_t *q;
      while (pb_next(d, m, &j, &g, &w, &q)) {
        float x; uint32_t u = (uint32_t)w; memcpy(&x, &u, 4); if (q) continue;
        if (g == 1) { found = w != 0; if (w == 3) temp = 0; }                       // 3 = greedy
        else if (g == 2 && w >= 1 && w <= 1024) topk = (int)w;
        else if (g == 3 && x > 0 && x <= 1) topp = x;
        else if (g == 4 && x >= 0 && x <= 10) temp = x;
      }
    }
  }
  return found;
}
static int sample(const float *lg) {
  int best = 0;
  if (temp <= 0) { for (int i = 1; i < vocab; i++) if (lg[i] > lg[best]) best = i; return best; }
  static int idx[1024]; static float val[1024]; int k = topk < 1 ? 1 : topk > 1024 ? 1024 : topk, n = 0;
  for (int i = 0; i < vocab; i++) {   // keep the top K, smallest last
    float x = lg[i]; if (n == k && x <= val[n - 1]) continue;
    int j = n < k ? n++ : n - 1; while (j > 0 && val[j - 1] < x) { val[j] = val[j - 1]; idx[j] = idx[j - 1]; j--; }
    val[j] = x; idx[j] = i;
  }
  double sum = 0, pr[1024]; for (int i = 0; i < n; i++) sum += pr[i] = exp((val[i] - val[0]) / temp);
  if (topp < 1) { double c = 0; int m = 0; while (m < n && c < topp * sum) c += pr[m++]; n = m; sum = c; }   // the likeliest words that make up TOP_P
  double r = drand48() * sum; for (int i = 0; i < n; i++) if ((r -= pr[i]) <= 0) return idx[i];
  return idx[n - 1];
}

// the embedder's [vocab, DIM] table: INT8 (9) or INT4 (17)
static int find_table(const void *tfl, size_t n, g4_tfl_tensor *t) {
  if (!g4_tfl_find_const(tfl, n, 0, 9, 2, t) && t->shape[0] > 0 && t->shape[1] == DIM && t->size >= (size_t)t->shape[0] * DIM) return 8;
  if (!g4_tfl_find_const(tfl, n, 0, 17, 2, t) && t->shape[0] > 0 && t->shape[1] == DIM && t->size >= (size_t)t->shape[0] * DIM / 2) return 4;
  return 0;
}

// the embedder among the TFL3 FlatBuffers in the bundle (read up to the file's end: its size is unknown when all is inline)
static int find_embedder(const uint8_t *f, size_t n, g4_tfl_tensor *t) {
  for (size_t o = 0; o + 8 < n; o += 16)
    if (!memcmp(f + o + 4, "TFL3", 4)) { int b = find_table(f + o, n - o, t); if (b) return b; }
  return 0;
}

// Load the TPU programs: one tflite with both (weights as external segments, shared), or one tflite per entry point
// whose DGC0 carries its own weights.
static int load_programs(const uint8_t *f, size_t n) {
  for (size_t o = 0; o + 8 < n; o += 16) {
    if (memcmp(f + o + 4, "TFL3", 4)) continue;
    static g4_tfl_prog tp[4]; size_t sz = 0; g4_buf *all = NULL;
    // up to the next tflite: tables can follow the last weights, so the end of the data is not the end of the file
    for (sz = 16; o + sz + 8 < n && memcmp(f + o + sz + 4, "TFL3", 4); ) sz += 16;
    if (o + sz + 8 >= n) sz = n - o;
    int np = g4_tfl_programs(f + o, n - o, 0, tp, 4); if (np <= 0) continue;
    if (tp[0].ndgc < 8 || (!tp[0].n_ext && tp[0].ndgc < 65536)) continue;   // the DISPATCH_OP wrapper
    if (tp[0].n_ext) {
      all = g4_alloc_param(D, sz); if (!all) { fprintf(stderr, "alloc %zu: %s\n", sz, g4_last_error(D)); return -1; }
      memcpy(all->host, f + o, sz); g4_flush(all);
      np = g4_tfl_programs(all->host, sz, all->va, tp, 4);
    }
    for (int i = 0; i < np; i++) {
      g4_model *m = tp[i].n_ext ? g4_load_ext(D, tp[i].dgc, tp[i].ndgc, tp[i].ext_va, tp[i].n_ext) : g4_load(D, tp[i].dgc, tp[i].ndgc);
      if (!m) { fprintf(stderr, "%s: load: %s\n", tp[i].name, g4_last_error(D)); return -1; }
      const g4_info *I = g4_model_info(m); int dec = strncmp(I->in[0].name, "decode_", 7) == 0;
      if (verbose) fprintf(stderr, "%s: %s, %d in, %d out, %d external segments\n", tp[i].name, dec ? "decode" : "prefill", I->nin, I->nout, tp[i].n_ext);
      P[dec].m = m; P[dec].info = I;
      if (bind(&P[dec], dec ? "decode_" : "prefill_128_")) { fprintf(stderr, "%s: bind failed (first input %s)\n", tp[i].name, I->in[0].name); return -1; }
    }
    if (all) g4_params_done(D, all);
  }
  return 0;
}

int main(int argc, char **argv) {
  g4_main_env(argv);
  if (argc < 3) {
    fprintf(stderr, "usage: %s MODEL.litertlm TOKENIZER.spm [-p PROMPT] [-n MAX] [-t TEMP] [-k TOP_K] [-P TOP_P] [-s SEED] [-v]\n", argv[0]);
    return 2;
  }
  const char *prompt = NULL, *a_t = NULL, *a_k = NULL, *a_p = NULL; int max_new = 1024; long seed = 0;
  for (int a = 3; a < argc; a++) {
    if (!strcmp(argv[a], "-v")) verbose = 1;
    else if (a + 1 < argc && !strcmp(argv[a], "-p")) prompt = argv[++a];
    else if (a + 1 < argc && !strcmp(argv[a], "-n")) max_new = atoi(argv[++a]);
    else if (a + 1 < argc && !strcmp(argv[a], "-t")) a_t = argv[++a];
    else if (a + 1 < argc && !strcmp(argv[a], "-k")) a_k = argv[++a];
    else if (a + 1 < argc && !strcmp(argv[a], "-P")) a_p = argv[++a];
    else if (a + 1 < argc && !strcmp(argv[a], "-s")) seed = atol(argv[++a]);
  }
  srand48(seed ? seed : (long)g4_now_ms());

  spm *sp = spm_load(argv[2]); if (!sp) return 1;
  int fd = open(argv[1], O_RDONLY); struct stat st;
  if (fd < 0 || fstat(fd, &st)) { perror(argv[1]); return 1; }
  const uint8_t *f = mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
  if (f == MAP_FAILED) { perror("mmap"); return 1; }
  double t0 = g4_now_ms();
  int own = bundle_sampling(f, st.st_size);
  if (a_t) temp = (float)atof(a_t);
  if (a_k) topk = atoi(a_k);
  if (a_p) topp = (float)atof(a_p);
  if (verbose) fprintf(stderr, "sampling: temperature %.2f, top-k %d, top-p %.2f (%s%s)\n", temp, topk, topp, own ? "from the bundle" : "Gemma's usual settings, the bundle has none", a_t || a_k || a_p ? ", changed by you" : "");

  g4_tfl_tensor E;
  if (!(emb_bits = find_embedder(f, st.st_size, &E)) || E.nscale != E.shape[0]) { fprintf(stderr, "not a Gemma 3 G4 bundle\n"); return 1; }
  emb_q = E.data; emb_s = E.scale; vocab = E.shape[0];
  madvise((void *)E.data, E.size, MADV_WILLNEED);

#ifndef __ANDROID__   // the top power levels, held until the end. On Android the library asks for them itself, only while it works
  setenv("G4_WL_TPU", "6", 0); setenv("G4_WL_MEM", "6", 0); setenv("G4_PSTATE", "6", 0);
#endif
  if (!(D = g4_open())) { fprintf(stderr, "open TPU failed\n"); return 1; }
  if (load_programs(f, st.st_size)) return 1;
  if (!P[0].m || !P[1].m || !P[1].io[LOGITS]) { fprintf(stderr, "bundle lacks prefill/decode\n"); return 1; }
  for (int i = 0; i < HEAD / 2; i++) { inv_g[i] = pow(1e6, -2.0 * i / HEAD); inv_l[i] = pow(1e4, -2.0 * i / HEAD); }
  if (verbose) fprintf(stderr, "loaded: %d layers, vocab %d, int%d embedder, %s K / %s V cache, %.0f ms\n", L, vocab, emb_bits,
                       KC[0]->size == (size_t)CTX * HEAD ? "int8" : "float", VC[0]->size == (size_t)CTX * HEAD ? "int8" : "float", g4_now_ms() - t0);

  int bos = spm_bos(sp), eos = spm_eos(sp), eot = -1;
  { int32_t t[4]; if (spm_encode(sp, "<end_of_turn>", 13, t, 4) == 1) eot = t[0]; }
  static int32_t tok[CTX + 8]; static char line[1 << 16], text[1 << 17];
  int pos = 0, pending = -1;
  for (int turn = 0; ; turn++) {
    if (prompt) { if (turn) break; snprintf(line, sizeof line, "%s", prompt); }
    else { fputs("> ", stderr); if (!fgets(line, sizeof line, stdin)) break; line[strcspn(line, "\n")] = 0; if (!*line) continue; }
    int n = 0;
    if (!pos) tok[n++] = bos;
    if (pending >= 0) tok[n++] = pending;
    snprintf(text, sizeof text, "%s<start_of_turn>user\n%s<end_of_turn>\n<start_of_turn>model\n", pos ? "\n" : "", line);
    int k = spm_encode(sp, text, (int)strlen(text), tok + n, CTX - n);
    if (pos + n + k >= CTX) { fprintf(stderr, "context full\n"); break; }
    n += k;
    double ts = g4_now_ms(), tf = 0; t_pre = t_dec = t_tpu = 0; n_pre = n_dec = 0; if (verbose) g4_clock_start();
    const float *lg = feed(tok, n, &pos); if (!lg) return 1;
    int out = 0; pending = -1;
    for (; out < max_new; out++) {
      int t = sample(lg);
      if (!out) tf = g4_now_ms() - ts;
      if (t == eot || t == eos) { pending = t; break; }
      char s[64]; int sl = spm_decode(sp, t, s, sizeof s); fwrite(s, 1, sl, stdout); fflush(stdout);
      if (pos >= CTX - 1) break;
      if (!(lg = feed(&t, 1, &pos))) return 1;
    }
    fputc('\n', stdout); fflush(stdout);
    if (verbose)
      fprintf(stderr, "[prompt %d tok, first token %.0f ms (%.1f tok/s prefill) | %d tok, %.2f tok/s decode | ctx %d | TPU %.0f ms | %s]\n", n, tf,
              n_pre ? n_pre * 1000.0 / t_pre : 0, out, n_dec ? n_dec * 1000.0 / t_dec : 0, pos, t_tpu, g4_clock_stop());
  }
  g4_close(D); spm_free(sp);
  return 0;
}
