// qwen35 — Qwen3.5 2B chat on the Tensor G4 NPU, from a tflite made with Google's Tensor SDK (see README.md).
//
// The model has prefill_N (a full block of N tokens, no logits) and decode (one token, with logits), each a single edgetpu
// op, run by libnpu_g4. A quarter of the layers are attention, the others are gated linear attention:
//   attention   kv_cache_k [heads][CTX][256] and kv_cache_v [heads][256][CTX], shared by both programs; the new tokens' rows
//               come back in kv_slice_k/v and are written into the cache here
//   linear      kv_cache_c/r, a state of fixed size that each call replaces: the output buffer is the next call's input
// Since a state can't be rewound or masked, a prefill block must be full; what is left of a prompt goes through decode.
//
// The embedding table is int8 and stays on the CPU (hf2emb.py).
//
// usage: qwen35 MODEL.tflite TABLE.emb TOKENIZER.tok [-p PROMPT] [-n MAX_TOKENS] [-t TEMP] [-k TOP_K] [-s SEED] [-T] [-v]
//        without -p: chat, one user turn per line of stdin; -T: let the model think first
#include "g4_tflite.h"
#include "tok.h"

#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define DIM 2048
#define HEAD 256
#define ROPE 64             // rotary part of a head
#define THETA 1e7
#define MASKED -1e4f        // what the model was checked with
#define NL 64               // most layers

enum { EMB, MASK, COS, SIN, LOGITS, NROLE };
static const char *const role_name[NROLE] = {"embeddings", "mask_global", "pos_emb_cos", "pos_emb_sin", "logits"};
typedef struct {
  g4_model *m; const g4_info *info; int rows;   // tokens per call
  g4_buf *in[G4_MAX_IO], *out[G4_MAX_IO];
  g4_buf *role[NROLE], *slice_k[NL], *slice_v[NL];
  int st_in[2][NL], st_out[2][NL];              // where the c and r states are in in[] and out[], or -1
} prog;

static g4_dev *D;
static g4_buf *KC[NL], *VC[NL];                 // attention layers: the cache
static g4_buf *ST[2][NL], *ST_next[2][NL];      // linear layers: the state c and r, and the buffer for the next one
static int L, ctx, heads;
static prog P[2];                               // prefill, decode
static const int8_t *emb_q; static const float *emb_s; static int vocab;
static double inv[ROPE / 2];
static int verbose;

static g4_buf *shared(g4_buf **b, size_t size) {
  if (*b) return (*b)->size == size ? *b : NULL;
  return *b = g4_alloc(D, size);
}

// "prefill_8_kv_cache_k_3" -> the part after the entry point's name; an output has "_output" behind it
static void short_name(char *o, size_t n, const char *s) {
  if (!strncmp(s, "decode_", 7)) s += 7;
  else if (!strncmp(s, "prefill_", 8)) { s += 8; s += strspn(s, "0123456789"); s += *s == '_'; }
  snprintf(o, n, "%s", s); char *e = strstr(o, "_output"); if (e) *e = 0;
}

static int bind(prog *p) {
  const g4_info *I = p->info; char n[64], c; int l;
  for (l = 0; l < NL; l++) p->st_in[0][l] = p->st_in[1][l] = p->st_out[0][l] = p->st_out[1][l] = -1;
  for (int k = 0; k < I->nin; k++) {
    size_t size = I->in[k].size; short_name(n, sizeof n, I->in[k].name);
    if (sscanf(n, "kv_cache_%c_%d", &c, &l) == 2) {
      if (l < 0 || l >= NL || !strchr("kvcr", c)) return -1;
      if (l >= L) L = l + 1;
      if (c == 'c' || c == 'r') {
        p->st_in[c == 'r'][l] = k;
        if (!shared(&ST[c == 'r'][l], size) || !shared(&ST_next[c == 'r'][l], size)) return -1;
      } else if (!(p->in[k] = shared(c == 'k' ? &KC[l] : &VC[l], size))) return -1;
      continue;
    }
    if (!(p->in[k] = g4_alloc(D, size))) return -1;
    for (int r = 0; r < LOGITS; r++) if (!strcmp(n, role_name[r])) p->role[r] = p->in[k];
  }
  for (int k = 0; k < I->nout; k++) {
    short_name(n, sizeof n, I->out[k].name);
    // the compiler renames the c states; each comes right before the r state of its layer
    int is_c = 0;
    if (k + 1 < I->nout && strncmp(n, "state_", 6) && strncmp(n, "kv_slice_", 9)) {
      short_name(n, sizeof n, I->out[k + 1].name); is_c = !strncmp(n, "state_r_", 8);
      if (!is_c) short_name(n, sizeof n, I->out[k].name);
    }
    if (sscanf(n, "state_%c_%d", &c, &l) == 2) {
      int s = c == 'r' && !is_c;
      if (l < 0 || l >= NL || !ST[s][l] || ST[s][l]->size != I->out[k].size) return -1;
      p->st_out[s][l] = k; continue;
    }
    if (!(p->out[k] = g4_alloc(D, I->out[k].size))) return -1;
    if (sscanf(n, "kv_slice_%c_%d", &c, &l) == 2 && l >= 0 && l < NL) *(c == 'k' ? &p->slice_k[l] : &p->slice_v[l]) = p->out[k];
    else if (!strcmp(n, role_name[LOGITS])) p->role[LOGITS] = p->out[k];
  }
  for (int r = 0; r < LOGITS; r++) if (!p->role[r]) { fprintf(stderr, "no %s input\n", role_name[r]); return -1; }
  p->rows = (int)(p->role[EMB]->size / (DIM * sizeof(float)));
  int width = (int)(p->role[MASK]->size / sizeof(float) / p->rows);
  if (ctx && ctx != width - p->rows) return -1;
  ctx = width - p->rows;
  return 0;
}

static void embed(float *dst, int tok) {
  const int8_t *q = emb_q + (size_t)tok * DIM; float s = emb_s[tok];
  for (int i = 0; i < DIM; i++) dst[i] = q[i] * s;
}

// the inputs for the tokens at POS..POS+rows-1; each sees the cache before POS and the block up to itself
static void fill(prog *p, const int32_t *tok, int pos) {
  int w = ctx + p->rows;
  for (int r = 0; r < p->rows; r++) {
    embed((float *)p->role[EMB]->host + (size_t)r * DIM, tok[r]);
    float *c = (float *)p->role[COS]->host + r * ROPE, *s = (float *)p->role[SIN]->host + r * ROPE;
    for (int i = 0; i < ROPE / 2; i++) {
      double a = (pos + r) * inv[i];
      c[i] = c[i + ROPE / 2] = (float)cos(a); s[i] = s[i + ROPE / 2] = (float)sin(a);
    }
    float *m = (float *)p->role[MASK]->host + (size_t)r * w;
    for (int j = 0; j < ctx; j++) m[j] = j < pos ? 0.f : MASKED;
    for (int j = 0; j < p->rows; j++) m[ctx + j] = j <= r ? 0.f : MASKED;
  }
}

static void cache_update(prog *p, int pos) {
  size_t f = sizeof(float), n = p->rows;
  for (int l = 0; l < L; l++) {
    if (!KC[l]) continue;
    g4_invalidate(p->slice_k[l]); g4_invalidate(p->slice_v[l]);
    const char *sk = p->slice_k[l]->host, *sv = p->slice_v[l]->host; char *k = KC[l]->host, *v = VC[l]->host;
    for (int h = 0; h < heads; h++) {
      size_t o = f * HEAD * ((size_t)h * ctx + pos);
      memcpy(k + o, sk + f * HEAD * h * n, f * HEAD * n); g4_flush_range(KC[l], o, f * HEAD * n);
    }
    for (int d = 0; d < heads * HEAD; d++) {
      size_t o = f * ((size_t)d * ctx + pos);
      memcpy(v + o, sv + f * d * n, f * n); g4_flush_range(VC[l], o, f * n);
    }
  }
}

static double t_tpu;
static int step(prog *p, const int32_t *tok, int pos) {
  fill(p, tok, pos);
  for (int r = 0; r < LOGITS; r++) g4_flush(p->role[r]);
  for (int s = 0; s < 2; s++) for (int l = 0; l < L; l++)
    if (ST[s][l]) { p->in[p->st_in[s][l]] = ST[s][l]; p->out[p->st_out[s][l]] = ST_next[s][l]; }
  double t0 = g4_now_ms(); int r = g4_run(D, p->m, p->in, p->out); t_tpu += g4_now_ms() - t0;
  if (r) { fprintf(stderr, "run: %s\n", g4_last_error(D)); return -1; }
  for (int s = 0; s < 2; s++) for (int l = 0; l < L; l++) { g4_buf *b = ST[s][l]; ST[s][l] = ST_next[s][l]; ST_next[s][l] = b; }
  cache_update(p, pos);
  if (p->role[LOGITS]) g4_invalidate(p->role[LOGITS]);
  return 0;
}

static double t_pre, t_dec; static int n_pre, n_dec;

// feed TOK[0..N-1] at *POS; the last one through decode. Returns the logits for what follows.
static const float *feed(const int32_t *tok, int n, int *pos) {
  double t0 = g4_now_ms();
  for (int i = 0; i < n; ) {
    prog *p = &P[n - i <= P[0].rows];
    if (step(p, tok + i, *pos)) return NULL;
    i += p->rows; *pos += p->rows;
  }
  if (n > 1) { t_pre += g4_now_ms() - t0; n_pre += n; } else { t_dec += g4_now_ms() - t0; n_dec++; }
  return P[1].role[LOGITS]->host;
}

static float temp; static int topk = 20;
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
  double r = drand48() * sum; for (int i = 0; i < n; i++) if ((r -= pr[i]) <= 0) return idx[i];
  return idx[n - 1];
}

static const uint8_t *map_file(const char *path, size_t *n) {
  int fd = open(path, O_RDONLY); struct stat st;
  if (fd < 0 || fstat(fd, &st)) { perror(path); return NULL; }
  const uint8_t *f = mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0); close(fd);
  if (f == MAP_FAILED) { perror(path); return NULL; }
  *n = st.st_size; return f;
}

static int load_programs(const uint8_t *f, size_t n) {
  static g4_tfl_prog tp[4]; int np = 0;
  for (size_t o = 0; o + 8 < n; o += 16) {   // the programs are in a tflite of their own, inside the one with the dispatch ops
    if (memcmp(f + o + 4, "TFL3", 4) || (np = g4_tfl_programs(f + o, n - o, 0, tp, 4)) <= 0) continue;
    if (tp[0].n_ext || tp[0].ndgc >= 65536) { f += o; n -= o; break; }
    np = 0;
  }
  if (np <= 0) { fprintf(stderr, "no NPU programs in the model\n"); return -1; }
  if (tp[0].n_ext) {                  // the weights are outside of the programs, which share them
    g4_buf *all = g4_alloc_param(D, n); if (!all) { fprintf(stderr, "alloc %zu: %s\n", n, g4_last_error(D)); return -1; }
    memcpy(all->host, f, n); g4_flush(all);
    np = g4_tfl_programs(all->host, n, all->va, tp, 4);
  }
  for (int i = 0; i < np; i++) {
    g4_model *m = tp[i].n_ext ? g4_load_ext(D, tp[i].dgc, tp[i].ndgc, tp[i].ext_va, tp[i].n_ext) : g4_load(D, tp[i].dgc, tp[i].ndgc);
    if (!m) { fprintf(stderr, "%s: load: %s\n", tp[i].name, g4_last_error(D)); return -1; }
    const g4_info *I = g4_model_info(m); prog *p = &P[!strncmp(I->in[0].name, "decode_", 7)];
    if (verbose) fprintf(stderr, "%s: %d in, %d out, %d external segments\n", tp[i].name, I->nin, I->nout, tp[i].n_ext);
    p->m = m; p->info = I;
    if (bind(p)) { fprintf(stderr, "%s: unexpected tensors (first input %s)\n", tp[i].name, I->in[0].name); return -1; }
  }
  if (!P[0].m || !P[1].m || !P[1].role[LOGITS] || P[1].rows != 1) { fprintf(stderr, "no prefill and decode\n"); return -1; }
  for (int l = 0; l < L; l++) {
    if (KC[l]) heads = (int)(KC[l]->size / sizeof(float) / HEAD / ctx);
    for (int i = 0; i < 2; i++)
      if (KC[l] ? !P[i].slice_k[l] || !P[i].slice_v[l] || VC[l]->size != KC[l]->size
                : P[i].st_in[0][l] < 0 || P[i].st_in[1][l] < 0 || P[i].st_out[0][l] < 0 || P[i].st_out[1][l] < 0) {
        fprintf(stderr, "layer %d is incomplete\n", l); return -1;
      }
    for (int s = 0; s < 2; s++) if (ST[s][l]) { memset(ST[s][l]->host, 0, ST[s][l]->size); g4_flush(ST[s][l]); }
    if (KC[l]) { memset(KC[l]->host, 0, KC[l]->size); g4_flush(KC[l]); memset(VC[l]->host, 0, VC[l]->size); g4_flush(VC[l]); }
  }
  return 0;
}

int main(int argc, char **argv) {
  if (argc < 4) {
    fprintf(stderr, "usage: %s MODEL.tflite TABLE.emb TOKENIZER.tok [-p PROMPT] [-n MAX] [-t TEMP] [-k TOP_K] [-s SEED] [-T] [-v]\n", argv[0]);
    return 2;
  }
  const char *prompt = NULL; int max_new = 1024, think = 0; long seed = 0;
  for (int a = 4; a < argc; a++) {
    if (!strcmp(argv[a], "-v")) verbose = 1;
    else if (!strcmp(argv[a], "-T")) think = 1;
    else if (a + 1 < argc && !strcmp(argv[a], "-p")) prompt = argv[++a];
    else if (a + 1 < argc && !strcmp(argv[a], "-n")) max_new = atoi(argv[++a]);
    else if (a + 1 < argc && !strcmp(argv[a], "-t")) temp = (float)atof(argv[++a]);
    else if (a + 1 < argc && !strcmp(argv[a], "-k")) topk = atoi(argv[++a]);
    else if (a + 1 < argc && !strcmp(argv[a], "-s")) seed = atol(argv[++a]);
  }
  srand48(seed ? seed : (long)g4_now_ms());

  lfm_tok *tk = tok_load(argv[3]); if (!tk) { fprintf(stderr, "%s: not a tokenizer file\n", argv[3]); return 1; }
  size_t nm, ne; const uint8_t *fm = map_file(argv[1], &nm), *fe = map_file(argv[2], &ne); if (!fm || !fe) return 1;
  double t0 = g4_now_ms();
  const uint32_t *eh = (const uint32_t *)(fe + 8);        // rows, DIM
  if (ne < 16 || memcmp(fe, "QWNEMB1", 8) || eh[1] != DIM || ne != 16 + (size_t)eh[0] * (sizeof(float) + DIM)) { fprintf(stderr, "%s: not a table from hf2emb.py\n", argv[2]); return 1; }
  emb_s = (const float *)(fe + 16); emb_q = (const int8_t *)(emb_s + eh[0]); vocab = tok_n_vocab(tk);   // the table has some rows more
  if ((uint32_t)vocab > eh[0]) { fprintf(stderr, "the tokenizer has more tokens than the table\n"); return 1; }

#ifndef __ANDROID__   // the top power levels, held until the end. On Android the library asks for them itself, only while it works
  setenv("G4_WL_TPU", "6", 0); setenv("G4_WL_MEM", "6", 0); setenv("G4_PSTATE", "6", 0);
#endif
  if (!(D = g4_open())) { fprintf(stderr, "open TPU failed\n"); return 1; }
  if (load_programs(fm, nm)) return 1;
  if (P[1].role[LOGITS]->size < vocab * sizeof(float)) { fprintf(stderr, "the tokenizer has more tokens than the logits\n"); return 1; }
  munmap((void *)fm, nm);
  for (int i = 0; i < ROPE / 2; i++) inv[i] = pow(THETA, -2.0 * i / ROPE);
  if (verbose) fprintf(stderr, "loaded: %d layers, vocab %d, context %d, prefill %d, %.0f ms\n", L, vocab, ctx, P[0].rows, g4_now_ms() - t0);

  int end = tok_find(tk, "<|im_end|>"), eos = tok_find(tk, "<|endoftext|>");
  int32_t *tok = malloc(sizeof *tok * (ctx + 8)); static char line[1 << 16];
  int pos = 0;
  for (int turn = 0; ; turn++) {
    if (prompt) { if (turn) break; snprintf(line, sizeof line, "%s", prompt); }
    else { fputs("> ", stderr); if (!fgets(line, sizeof line, stdin)) break; line[strcspn(line, "\n")] = 0; if (!*line) { turn--; continue; } }
    // the chat template; what a user writes is text only, even if it looks like a special token
    const char *a = turn ? "<|im_end|>\n<|im_start|>user\n" : "<|im_start|>user\n";
    const char *b = think ? "<|im_end|>\n<|im_start|>assistant\n<think>\n" : "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    int n = tok_encode(tk, a, strlen(a), 1, tok, ctx);
    n += tok_encode(tk, line, strlen(line), 0, tok + n, ctx - n);
    if (n < ctx) n += tok_encode(tk, b, strlen(b), 1, tok + n, ctx - n);
    if (pos + n >= ctx) { fprintf(stderr, "context full\n"); break; }
    double ts = g4_now_ms(), tf = 0; t_pre = t_dec = t_tpu = 0; n_pre = n_dec = 0; if (verbose) g4_clock_start();
    const float *lg = feed(tok, n, &pos); if (!lg) return 1;
    int out = 0;
    for (; out < max_new; out++) {
      int32_t t = sample(lg);
      if (!out) tf = g4_now_ms() - ts;
      if (t == end || t == eos) break;
      int sl; const char *s = tok_piece(tk, t, &sl); fwrite(s, 1, sl, stdout); fflush(stdout);
      if (pos >= ctx) break;
      if (!(lg = feed(&t, 1, &pos))) return 1;
    }
    fputc('\n', stdout); fflush(stdout);
    if (verbose)
      fprintf(stderr, "[prompt %d tok, first token %.0f ms (%.1f tok/s prefill) | %d tok, %.2f tok/s decode | ctx %d | TPU %.0f ms | %s]\n", n, tf,
              n_pre ? n_pre * 1000.0 / t_pre : 0, out, n_dec ? n_dec * 1000.0 / t_dec : 0, pos, t_tpu, g4_clock_stop());
  }
  g4_close(D); tok_free(tk); free(tok);
  return 0;
}
