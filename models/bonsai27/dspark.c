// dspark.c — PrismML DSpark speculative drafter for Bonsai-27B (Bonsai-27B-dspark-Q4_1.gguf), CPU side, plain C + OpenMP.
// Follows PrismML-Eng/llama.cpp (branch prism) src/models/dspark.cpp + common/speculative.cpp (legacy Markov path):
//   context rows : target l_out at layers dspark.target_layers (5 x 5120, concatenated) -> fc -> RMSNorm(hidden_norm) = c;
//                  c is the K/V source of every drafter layer (not carried through the residual stream); K/V cached per position
//   draft block  : [anchor, mask x 3] at positions start..start+3, embedding (shared Q1_0 token_embd) + log-SNR embedding
//                  (slot 0 = max_log_snr, others = min_log_snr); 6 non-causal layers (q/k RMSNorm per head, NEOX rope over all
//                  128 dims, base 1e7, GQA 40/4), SwiGLU FFN; RMSNorm(output_norm) -> LM head (shared with the target: the
//                  caller runs it on the NPU) -> + Markov bias B * A[prev] chained token by token -> argmax (mask excluded).
// Matmuls use ggml's Q4_1 x Q8_1 dot kernels (ggml-cpu type traits).
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <omp.h>
#include <arm_neon.h>
#include "ggml.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include "dspark.h"

enum { E = 5120, NH = 40, NKV = 4, HD = 128, NFF = 5120, NL_D = 6, BS = 4, NCAP = 5, RANK = 256, NFREQ = 128 };
typedef struct {
  const uint8_t *wq, *wk, *wv, *wo, *wg, *wu, *wd; const float *an, *fn, *qn, *kn;
  float *K, *V;                                                  // [W][NKV*HD], slot = pos % W
} DL;
struct Dspark {
  int vocab, mask_id, W, tl[NCAP]; float eps, rope_base;
  const uint8_t *fc, *mb, *embd; const uint16_t *ma; const float *hnorm, *onorm;
  float snr[2][E];                                               // log-SNR embedding: [0] = slot 0 (clean anchor), [1] = mask slots
  DL L[NL_D]; int lo, hi;                                        // cached context positions [lo, hi)
  struct gguf_context *g; uint8_t *map; size_t off, mapn;
  float *nb; long mk_cand, mk_steps;                             // Markov: |B[v]| (dequantized row norms) for the exact pruned argmax
  const struct ggml_type_traits_cpu *t41, *t81;
};
static size_t rs41(int k) { return ggml_row_size(GGML_TYPE_Q4_1, k); }
static size_t rs81(int k) { return ggml_row_size(GGML_TYPE_Q8_1, k); }
static const void *dt(Dspark *d, const char *name, int type) {
  int64_t id = gguf_find_tensor(d->g, name);
  if (id < 0) { fprintf(stderr, "dspark: tensor %s missing\n", name); exit(1); }
  if (type >= 0 && (int)gguf_get_tensor_type(d->g, id) != type) { fprintf(stderr, "dspark: %s type %d, want %d\n", name, (int)gguf_get_tensor_type(d->g, id), type); exit(1); }
  return d->map + d->off + gguf_get_tensor_offset(d->g, id);
}
static float bf(uint16_t v) { uint32_t u = (uint32_t)v << 16; float f; memcpy(&f, &u, 4); return f; }
static float h16(uint16_t h) { _Float16 x; memcpy(&x, &h, 2); return (float)x; }

// Y[r][o] = W[o] . X[r], W = N rows of K (Q4_1), X = nr rows (f32, quantized to Q8_1 here)
static void mm41(Dspark *d, const uint8_t *W, int N, int K, const float *X, int nr, float *Y) {
  const size_t wr = rs41(K), xr = rs81(K); uint8_t *xq = malloc(xr * nr);
  for (int r = 0; r < nr; ++r) d->t81->from_float(X + (size_t)r * K, xq + xr * r, K);
  #pragma omp parallel for schedule(static)
  for (int o = 0; o < N; ++o) for (int r = 0; r < nr; ++r) d->t41->vec_dot(K, Y + (size_t)r * N + o, 0, W + wr * o, 0, xq + xr * r, 0, 1);
  free(xq);
}
static void rms(float *x, const float *w, int n, float eps) {
  float s = 0; for (int i = 0; i < n; ++i) s += x[i] * x[i];
  float r = 1.0f / sqrtf(s / n + eps); for (int i = 0; i < n; ++i) x[i] *= r * w[i];
}
static void rope_neox(float *x, int pos, float base) {          // all HD dims: pairs (i, i + HD/2)
  for (int i = 0; i < HD / 2; ++i) {
    float th = pos * powf(base, -2.0f * i / HD), c = cosf(th), s = sinf(th), a = x[i], b = x[i + HD / 2];
    x[i] = a * c - b * s; x[i + HD / 2] = a * s + b * c;
  }
}
static void embed(Dspark *d, int tok, float *x) {                // Q1_0 row: per 128 values {fp16 d, 16 B sign bits}
  const uint8_t *row = d->embd + (size_t)tok * (E / 128) * 18;
  for (int g = 0; g < E / 128; ++g) {
    const uint8_t *b = row + g * 18; float s = h16((uint16_t)(b[0] | b[1] << 8));
    for (int i = 0; i < 128; ++i) x[g * 128 + i] = ((b[2 + i / 8] >> (i % 8)) & 1) ? s : -s;
  }
}

Dspark *dspark_load(const char *path, int window) {
  Dspark *d = calloc(1, sizeof *d);
  struct gguf_init_params gp = { .no_alloc = true, .ctx = NULL }; d->g = gguf_init_from_file(path, gp);
  if (!d->g) { fprintf(stderr, "dspark: cannot open %s\n", path); return NULL; }
  int fd = open(path, O_RDONLY); struct stat st; fstat(fd, &st); d->mapn = st.st_size;
  d->map = mmap(NULL, d->mapn, PROT_READ, MAP_SHARED, fd, 0); close(fd); d->off = gguf_get_data_offset(d->g);
  #define KU(k) gguf_get_val_u32(d->g, gguf_find_key(d->g, k))
  if (KU("dspark.block_count") != NL_D || KU("dspark.embedding_length") != E || KU("dspark.attention.head_count") != NH ||
      KU("dspark.attention.head_count_kv") != NKV || KU("dspark.dspark.block_size") != BS || KU("dspark.dspark.markov_rank") != RANK) {
    fprintf(stderr, "dspark: unexpected hyperparameters\n"); return NULL;
  }
  d->mask_id = KU("dspark.dspark.mask_token_id"); d->vocab = KU("dspark.vocab_size");
  d->eps = gguf_get_val_f32(d->g, gguf_find_key(d->g, "dspark.attention.layer_norm_rms_epsilon"));
  d->rope_base = gguf_get_val_f32(d->g, gguf_find_key(d->g, "dspark.rope.freq_base"));
  int64_t ka = gguf_find_key(d->g, "dspark.dspark.target_layers");
  if (gguf_get_arr_n(d->g, ka) != NCAP) { fprintf(stderr, "dspark: want %d target layers\n", NCAP); return NULL; }
  for (int i = 0; i < NCAP; ++i) d->tl[i] = ((const int32_t *)gguf_get_arr_data(d->g, ka))[i];
  float mn = gguf_get_val_f32(d->g, gguf_find_key(d->g, "dspark.dspark.min_log_snr")), mx = gguf_get_val_f32(d->g, gguf_find_key(d->g, "dspark.dspark.max_log_snr"));
  ggml_cpu_init(); d->t41 = ggml_get_type_traits_cpu(GGML_TYPE_Q4_1); d->t81 = ggml_get_type_traits_cpu(GGML_TYPE_Q8_1);
  d->fc = dt(d, "dspark.fc.weight", GGML_TYPE_Q4_1); d->hnorm = dt(d, "dspark.hidden_norm.weight", GGML_TYPE_F32);
  d->onorm = dt(d, "output_norm.weight", GGML_TYPE_F32); d->embd = dt(d, "token_embd.weight", 41);
  d->ma = dt(d, "dspark.markov_head_a.weight", GGML_TYPE_BF16); d->mb = dt(d, "dspark.markov_head_b.weight", GGML_TYPE_Q4_1);
  {                                                              // log-SNR embeddings (two distinct rows), computed once
    const uint16_t *w1 = dt(d, "dspark.log_snr_fc1.weight", GGML_TYPE_BF16), *w2 = dt(d, "dspark.log_snr_fc2.weight", GGML_TYPE_BF16);
    const float *b1 = dt(d, "dspark.log_snr_fc1.bias", GGML_TYPE_F32), *b2 = dt(d, "dspark.log_snr_fc2.bias", GGML_TYPE_F32);
    for (int s = 0; s < 2; ++s) {
      float ls = s == 0 ? mx : mn, t = (ls - mn) / (mx - mn) * 1000.0f, feat[NFREQ], *hid = malloc(E * 4);
      for (int i = 0; i < NFREQ / 2; ++i) { float fr = expf(-logf(10000.0f) * i / (NFREQ / 2)); feat[i] = sinf(t * fr); feat[NFREQ / 2 + i] = cosf(t * fr); }
      for (int o = 0; o < E; ++o) { float a = b1[o]; for (int i = 0; i < NFREQ; ++i) a += bf(w1[(size_t)o * NFREQ + i]) * feat[i]; hid[o] = a / (1.0f + expf(-a)); }
      #pragma omp parallel for
      for (int o = 0; o < E; ++o) { float a = b2[o]; for (int i = 0; i < E; ++i) a += bf(w2[(size_t)o * E + i]) * hid[i]; d->snr[s][o] = a; }
      free(hid);
    }
  }
  char nm[96]; d->W = window;
  for (int l = 0; l < NL_D; ++l) {
    DL *L = &d->L[l];
    #define T41(f, s) snprintf(nm, sizeof nm, "blk.%d." s ".weight", l); L->f = dt(d, nm, GGML_TYPE_Q4_1);
    #define TF(f, s) snprintf(nm, sizeof nm, "blk.%d." s ".weight", l); L->f = dt(d, nm, GGML_TYPE_F32);
    T41(wq, "attn_q") T41(wk, "attn_k") T41(wv, "attn_v") T41(wo, "attn_output") T41(wg, "ffn_gate") T41(wu, "ffn_up") T41(wd, "ffn_down")
    TF(an, "attn_norm") TF(fn, "ffn_norm") TF(qn, "attn_q_norm") TF(kn, "attn_k_norm")
    L->K = malloc(sizeof(float) * window * NKV * HD); L->V = malloc(sizeof(float) * window * NKV * HD);
  }
  d->lo = d->hi = 0;
  return d;
}
const int *dspark_target_layers(const Dspark *d) { return d->tl; }
int dspark_mask_token(const Dspark *d) { return d->mask_id; }
const float *dspark_output_norm(const Dspark *d) { return d->onorm; }
void dspark_reset(Dspark *d, int pos) { d->lo = d->hi = pos; }
int dspark_cached(const Dspark *d) { return d->hi; }

// context rows: F [n][NCAP*E] = target l_out at the tap layers for positions pos0..pos0+n-1 (must continue the cache)
void dspark_add_ctx(Dspark *d, const float *F, int n, int pos0) {
  if (pos0 != d->hi) { fprintf(stderr, "dspark: context gap (cache ends at %d, rows start at %d)\n", d->hi, pos0); d->lo = d->hi = pos0; }
  if (n > d->W) { F += (size_t)(n - d->W) * NCAP * E; pos0 += n - d->W; n = d->W; d->lo = d->hi = pos0; }
  float *c = malloc(sizeof(float) * n * E), *kv = malloc(sizeof(float) * n * NKV * HD);
  mm41(d, d->fc, E, NCAP * E, F, n, c);
  for (int r = 0; r < n; ++r) rms(c + (size_t)r * E, d->hnorm, E, d->eps);
  for (int l = 0; l < NL_D; ++l) {
    DL *L = &d->L[l];
    mm41(d, L->wk, NKV * HD, E, c, n, kv);
    for (int r = 0; r < n; ++r) for (int h = 0; h < NKV; ++h) {
      float *k = kv + ((size_t)r * NKV + h) * HD; rms(k, L->kn, HD, d->eps); rope_neox(k, pos0 + r, d->rope_base);
    }
    for (int r = 0; r < n; ++r) memcpy(L->K + (size_t)((pos0 + r) % d->W) * NKV * HD, kv + (size_t)r * NKV * HD, NKV * HD * 4);
    mm41(d, L->wv, NKV * HD, E, c, n, kv);
    for (int r = 0; r < n; ++r) memcpy(L->V + (size_t)((pos0 + r) % d->W) * NKV * HD, kv + (size_t)r * NKV * HD, NKV * HD * 4);
  }
  d->hi = pos0 + n; if (d->hi - d->lo > d->W) d->lo = d->hi - d->W;
  free(c); free(kv);
}

// draft block for anchor token `anchor` at position `start` (= cache end): out[BS][E] = RMSNorm(output_norm)(trunk), the rows
// the shared LM head takes (logits row k predicts the token at start + 1 + k)
void dspark_trunk(Dspark *d, int anchor, int start, float *out) {
  if (start != d->hi) fprintf(stderr, "dspark: anchor at %d but cache ends at %d\n", start, d->hi);
  static float x[BS][E], h[BS][E], q[BS][NH * HD], k[BS][NKV * HD], v[BS][NKV * HD], at[BS][NH * HD], g[BS][NFF], u[BS][NFF], t[BS][E];
  for (int r = 0; r < BS; ++r) { embed(d, r == 0 ? anchor : d->mask_id, x[r]); for (int i = 0; i < E; ++i) x[r][i] += d->snr[r == 0 ? 0 : 1][i]; }
  const int nc = d->hi - d->lo; const float scale = 1.0f / sqrtf((float)HD);
  for (int l = 0; l < NL_D; ++l) {
    DL *L = &d->L[l];
    for (int r = 0; r < BS; ++r) { memcpy(h[r], x[r], E * 4); rms(h[r], L->an, E, d->eps); }
    mm41(d, L->wq, NH * HD, E, h[0], BS, q[0]); mm41(d, L->wk, NKV * HD, E, h[0], BS, k[0]); mm41(d, L->wv, NKV * HD, E, h[0], BS, v[0]);
    for (int r = 0; r < BS; ++r) {
      for (int hh = 0; hh < NH; ++hh) { rms(q[r] + hh * HD, L->qn, HD, d->eps); rope_neox(q[r] + hh * HD, start + r, d->rope_base); }
      for (int hh = 0; hh < NKV; ++hh) { rms(k[r] + hh * HD, L->kn, HD, d->eps); rope_neox(k[r] + hh * HD, start + r, d->rope_base); }
    }
    #pragma omp parallel for schedule(dynamic)
    for (int job = 0; job < BS * NH; ++job) {                    // non-causal: every block row sees the whole cache + the block
      const int r = job / NH, hh = job % NH, g0 = hh / (NH / NKV); const float *qq = q[r] + hh * HD;
      float *sc = malloc(sizeof(float) * (nc + BS)), mxs = -1e30f, sum = 0, acc[HD]; memset(acc, 0, sizeof acc);
      for (int j = 0; j < nc; ++j) { const float *kk = L->K + (size_t)((d->lo + j) % d->W) * NKV * HD + g0 * HD; float s = 0; for (int i = 0; i < HD; ++i) s += qq[i] * kk[i]; sc[j] = s * scale; }
      for (int j = 0; j < BS; ++j) { const float *kk = k[j] + g0 * HD; float s = 0; for (int i = 0; i < HD; ++i) s += qq[i] * kk[i]; sc[nc + j] = s * scale; }
      for (int j = 0; j < nc + BS; ++j) if (sc[j] > mxs) mxs = sc[j];
      for (int j = 0; j < nc + BS; ++j) { sc[j] = expf(sc[j] - mxs); sum += sc[j]; }
      for (int j = 0; j < nc + BS; ++j) {
        const float *vv = j < nc ? L->V + (size_t)((d->lo + j) % d->W) * NKV * HD + g0 * HD : v[j - nc] + g0 * HD, p = sc[j] / sum;
        for (int i = 0; i < HD; ++i) acc[i] += p * vv[i];
      }
      memcpy(at[r] + hh * HD, acc, sizeof acc); free(sc);
    }
    mm41(d, L->wo, E, NH * HD, at[0], BS, t[0]);
    for (int r = 0; r < BS; ++r) for (int i = 0; i < E; ++i) x[r][i] += t[r][i];
    for (int r = 0; r < BS; ++r) { memcpy(h[r], x[r], E * 4); rms(h[r], L->fn, E, d->eps); }
    mm41(d, L->wg, NFF, E, h[0], BS, g[0]); mm41(d, L->wu, NFF, E, h[0], BS, u[0]);
    for (int r = 0; r < BS; ++r) for (int i = 0; i < NFF; ++i) g[r][i] = g[r][i] / (1.0f + expf(-g[r][i])) * u[r][i];
    mm41(d, L->wd, E, NFF, g[0], BS, t[0]);
    for (int r = 0; r < BS; ++r) for (int i = 0; i < E; ++i) x[r][i] += t[r][i];
  }
  for (int r = 0; r < BS; ++r) { memcpy(out + (size_t)r * E, x[r], E * 4); rms(out + (size_t)r * E, d->onorm, E, d->eps); }
}

// logits [BS][vocab] (base head output for the block rows) -> nd draft tokens: argmax_{v != mask}(logits[k][v] + B[v] . A[prev]),
// prev = anchor for k = 0, then the previous draft token (sequential, never batched over the mask token)
static void markov_full(Dspark *d, const float *lg, const uint8_t *aq, int *bid_out, float *bv_out) {   // reference: every v
  const size_t br = rs41(RANK); int nt = omp_get_max_threads(); float bv[64]; int bi[64];
  for (int i = 0; i < nt; ++i) { bv[i] = -INFINITY; bi[i] = 0; }
  #pragma omp parallel
  {
    int tid = omp_get_thread_num(); float best = -INFINITY; int bid = d->mask_id == 0 ? 1 : 0;
    #pragma omp for schedule(static)
    for (int vv = 0; vv < d->vocab; ++vv) {
      if (vv == d->mask_id) continue;
      float b; d->t41->vec_dot(RANK, &b, 0, d->mb + br * vv, 0, aq, 0, 1); b += lg[vv];
      if (b > best) { best = b; bid = vv; }
    }
    bv[tid] = best; bi[tid] = bid;
  }
  int best = bi[0]; float bvv = bv[0];
  for (int i = 1; i < nt; ++i) if (bv[i] > bvv || (bv[i] == bvv && bi[i] < best)) { bvv = bv[i]; best = bi[i]; }
  *bid_out = best; *bv_out = bvv;
}
// logits [BS][vocab] (base head output for the block rows) -> nd draft tokens: argmax_{v != mask}(logits[k][v] + B[v] . A[prev]),
// prev = anchor for k = 0, then the previous draft token. Exact pruned argmax (2026-11-05): |B[v] . a| <= |B[v]| |a| (Cauchy-
// Schwarz on the dequantized rows, which is what the Q4_1 x Q8_1 dot computes), so only v with logits[v] + |B[v]| |a| above the
// best exact score found so far can win. Same result and tie-break (smallest index) as scanning every v; BN_MK_STAT=1 checks that.
void dspark_markov(Dspark *d, const float *logits, int anchor, int nd, int *out) {
  const size_t br = rs41(RANK); float a[RANK]; uint8_t aq[64 * RANK]; int prev = anchor; static int stat = -1;
  if (stat < 0) stat = getenv("BN_MK_STAT") != NULL;
  if (!d->nb) {                                                  // row norms of the dequantized Q4_1 rows (once)
    d->nb = malloc(sizeof(float) * d->vocab);
    #pragma omp parallel for schedule(static)
    for (int vv = 0; vv < d->vocab; ++vv) {
      const uint8_t *row = d->mb + br * vv; double s2 = 0;
      for (int k = 0; k < RANK / 32; ++k) {
        const uint8_t *blk = row + k * 20; const float dd = h16((uint16_t)(blk[0] | blk[1] << 8)), mm = h16((uint16_t)(blk[2] | blk[3] << 8));
        for (int j = 0; j < 16; ++j) { const float x0 = dd * (blk[4 + j] & 15) + mm, x1 = dd * (blk[4 + j] >> 4) + mm; s2 += (double)x0 * x0 + (double)x1 * x1; }
      }
      d->nb[vv] = (float)sqrt(s2);
    }
  }
  for (int kk = 0; kk < nd; ++kk) {
    for (int i = 0; i < RANK; ++i) a[i] = bf(d->ma[(size_t)prev * RANK + i]);
    d->t81->from_float(a, aq, RANK);
    float aqd[RANK];                                             // |a| from the Q8_1 values the dot uses: block {d, s, qs[32]}
    double na2 = 0;
    for (int k = 0; k < RANK / 32; ++k) {
      const uint8_t *blk = aq + k * 36; const float dd = h16((uint16_t)(blk[0] | blk[1] << 8));
      for (int j = 0; j < 32; ++j) { aqd[k * 32 + j] = dd * (int8_t)blk[4 + j]; na2 += (double)aqd[k * 32 + j] * aqd[k * 32 + j]; }
    }
    const float na = (float)sqrt(na2) * 1.001f + 1e-3f;          // margin: the dot uses fp16 d*sum(q) per Q8_1 block
    const float *lg = logits + (size_t)kk * d->vocab;
    int v0 = d->mask_id == 0 ? 1 : 0;                            // seed: the best logit (exact score); parallel scans, exact merge
    { int nt = omp_get_max_threads(), si[64]; float sv[64];
      #pragma omp parallel
      { int tid = omp_get_thread_num(), b = v0; float bv_ = -INFINITY;
        #pragma omp for schedule(static)
        for (int vv = 0; vv < d->vocab; ++vv) if (vv != d->mask_id && lg[vv] > bv_) { bv_ = lg[vv]; b = vv; }
        si[tid] = b; sv[tid] = bv_; }
      float m_ = -INFINITY; for (int i = 0; i < nt; ++i) if (sv[i] > m_ || (sv[i] == m_ && si[i] < v0)) { m_ = sv[i]; v0 = si[i]; } }
    float best0; d->t41->vec_dot(RANK, &best0, 0, d->mb + br * v0, 0, aq, 0, 1); best0 += lg[v0];
    float best = best0; int bid = v0; long nc = 1;
    { int nt = omp_get_max_threads(), bi_[64]; float bv_[64]; long cn[64];
      #pragma omp parallel
      { int tid = omp_get_thread_num(), b = v0; float bb = best0; long c = 0;
        #pragma omp for schedule(static)
        for (int vv = 0; vv < d->vocab; ++vv) {                  // candidates whose upper bound reaches the seed's exact score
          if (vv == d->mask_id || vv == v0 || lg[vv] + d->nb[vv] * na < best0) continue;
          float x; d->t41->vec_dot(RANK, &x, 0, d->mb + br * vv, 0, aq, 0, 1); x += lg[vv]; c++;
          if (x > bb || (x == bb && vv < b)) { bb = x; b = vv; }
        }
        bi_[tid] = b; bv_[tid] = bb; cn[tid] = c; }
      for (int i = 0; i < nt; ++i) { nc += cn[i]; if (bv_[i] > best || (bv_[i] == best && bi_[i] < bid)) { best = bv_[i]; bid = bi_[i]; } } }
    d->mk_cand += nc; d->mk_steps++;
    if (stat) {
      int fb; float fv; markov_full(d, lg, aq, &fb, &fv);
      fprintf(stderr, "[markov] step %d: candidates %ld of %d; pruned %d (%.4f) full %d (%.4f)%s\n", kk, nc, d->vocab, bid, best, fb, fv, fb == bid ? "" : "  MISMATCH");
    }
    out[kk] = bid; prev = bid;
  }
}
double dspark_markov_cand(const Dspark *d) { return d->mk_steps ? (double)d->mk_cand / d->mk_steps : 0; }
// ---- accessors for the NPU path (bonsai_npu.c runs the trunk + context projections as NPU programs) ----
void dspark_block_input(Dspark *d, int anchor, float *x) {      // x [BS][E] = embedding(anchor, mask x3) + log-SNR rows
  for (int r = 0; r < BS; ++r) { embed(d, r == 0 ? anchor : d->mask_id, x + (size_t)r * E); for (int i = 0; i < E; ++i) x[(size_t)r * E + i] += d->snr[r == 0 ? 0 : 1][i]; }
}
void dspark_k_post(const Dspark *d, int l, float *k, int pos) { // raw k [NKV*HD] of layer l -> per-head RMSNorm(attn_k_norm) + NEOX rope at pos
  for (int h = 0; h < NKV; ++h) { rms(k + h * HD, d->L[l].kn, HD, d->eps); rope_neox(k + h * HD, pos, d->rope_base); }
}
float dspark_rope_base(const Dspark *d) { return d->rope_base; }
int dspark_window(const Dspark *d) { return d->W; }
void dspark_markov_a(const Dspark *d, int tok, float *a) { for (int i = 0; i < RANK; ++i) a[i] = bf(d->ma[(size_t)tok * RANK + i]); }   // A[tok] (256)
int dspark_vocab(const Dspark *d) { return d->vocab; }
#include <arm_neon.h>
void dspark_markov_biases(const Dspark *d, const int *v, int n, const float *a, float *y) {   // y[i] = B[v[i]] . a on the dequantized Q4_1 rows
  const size_t br = rs41(RANK); float sa[RANK / 32]; for (int k = 0; k < RANK / 32; ++k) { sa[k] = 0; for (int j = 0; j < 32; ++j) sa[k] += a[k * 32 + j]; }
  for (int i = 0; i < n; ++i) {                                  // block = {fp16 d, fp16 m, 32 nibbles}: sum = d * (n . a) + m * sum(a)
    const uint8_t *row = d->mb + br * v[i]; float s = 0; if (i + 8 < n) __builtin_prefetch(d->mb + br * v[i + 8]);
    for (int k = 0; k < RANK / 32; ++k) {
      const uint8_t *b = row + k * 20; const uint8x16_t q = vld1q_u8(b + 4), h[2] = { vandq_u8(q, vdupq_n_u8(15)), vshrq_n_u8(q, 4) }; const float *x = a + k * 32; float32x4_t t = vdupq_n_f32(0);
      for (int g = 0; g < 2; ++g) { const uint16x8_t l = vmovl_u8(vget_low_u8(h[g])), u = vmovl_u8(vget_high_u8(h[g]));
        t = vfmaq_f32(t, vcvtq_f32_u32(vmovl_u16(vget_low_u16(l))), vld1q_f32(x + 16 * g)); t = vfmaq_f32(t, vcvtq_f32_u32(vmovl_u16(vget_high_u16(l))), vld1q_f32(x + 16 * g + 4));
        t = vfmaq_f32(t, vcvtq_f32_u32(vmovl_u16(vget_low_u16(u))), vld1q_f32(x + 16 * g + 8)); t = vfmaq_f32(t, vcvtq_f32_u32(vmovl_u16(vget_high_u16(u))), vld1q_f32(x + 16 * g + 12)); }
      s += h16((uint16_t)(b[0] | b[1] << 8)) * vaddvq_f32(t) + h16((uint16_t)(b[2] | b[3] << 8)) * sa[k];
    }
    y[i] = s;
  }
}
