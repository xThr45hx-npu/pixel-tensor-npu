// spm_bpe.c — see spm_bpe.h.
#include "spm_bpe.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { T_NORMAL = 1, T_UNKNOWN = 2, T_CONTROL = 3, T_USER = 4, T_UNUSED = 5, T_BYTE = 6 };
typedef struct { const uint8_t *s; int len; float score; int type; } piece;
typedef struct { int child, sib, id; uint8_t c; } tnode;        // trie of user-defined pieces (longest-prefix match)
struct spm {
  uint8_t *raw; piece *p; int n; int32_t *ht; uint32_t hmask; int byte_id[256];
  int bos, eos, unk, byte_fallback, add_dummy_prefix, escape_ws;
  tnode *tr; int ntr, ctr;
};

static uint64_t rd_varint(const uint8_t **q, const uint8_t *e) {
  uint64_t r = 0; int sh = 0; while (*q < e && sh < 64) { uint8_t c = *(*q)++; r |= (uint64_t)(c & 0x7f) << sh; sh += 7; if (c < 0x80) break; } return r;
}
// iterate protobuf fields: returns 0 at end; sets field, wire type, and value (varint) or bytes (ptr, len)
static int next_field(const uint8_t **q, const uint8_t *e, int *f, int *w, uint64_t *v, const uint8_t **b, int *bl) {
  if (*q >= e) return 0; uint64_t k = rd_varint(q, e); *f = (int)(k >> 3); *w = (int)(k & 7);
  if (*w == 0) *v = rd_varint(q, e);
  else if (*w == 1) { if (e - *q < 8) return -1; *b = *q; *bl = 8; *q += 8; }
  else if (*w == 5) { if (e - *q < 4) return -1; *b = *q; *bl = 4; memcpy(v, *q, 4); *q += 4; }
  else if (*w == 2) { uint64_t n = rd_varint(q, e); if (n > (uint64_t)(e - *q) || n > INT32_MAX) return -1; *b = *q; *bl = (int)n; *q += n; }
  else return -1;
  return *q <= e ? 1 : -1;
}
static uint32_t hsh(const uint8_t *s, int n) { uint32_t h = 2166136261u; for (int i = 0; i < n; ++i) { h ^= s[i]; h *= 16777619u; } return h; }
static int lookup(const spm *m, const uint8_t *s, int n) {
  for (uint32_t i = hsh(s, n) & m->hmask;; i = (i + 1) & m->hmask) {
    int id = m->ht[i]; if (id < 0) return -1;
    if (m->p[id].len == n && !memcmp(m->p[id].s, s, n)) return id;
  }
}
static int trie_child(spm *m, int node, uint8_t c, int create) {
  for (int k = m->tr[node].child; k >= 0; k = m->tr[k].sib) if (m->tr[k].c == c) return k;
  if (!create) return -1;
  if (m->ntr == m->ctr) { m->ctr *= 2; m->tr = realloc(m->tr, sizeof(tnode) * m->ctr); }
  int k = m->ntr++; m->tr[k] = (tnode){-1, m->tr[node].child, -1, c}; m->tr[node].child = k; return k;
}
spm *spm_load(const char *path) {
  FILE *f = fopen(path, "rb"); if (!f) { perror(path); return NULL; }
  fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
  if (n <= 0) { fclose(f); return NULL; }
  spm *m = calloc(1, sizeof *m); if (m) m->raw = malloc(n); const int got = m && m->raw && fread(m->raw, 1, n, f) == (size_t)n; fclose(f); if (!got) goto no;
  m->bos = 1; m->eos = 2; m->unk = 0; m->escape_ws = 1; m->add_dummy_prefix = 1; int cap = 1024; m->p = malloc(sizeof(piece) * cap); if (!m->p) goto no;
  const uint8_t *q = m->raw, *e = m->raw + n, *b; int fl, w, bl; uint64_t v;
  while (next_field(&q, e, &fl, &w, &v, &b, &bl) > 0) {
    if (fl == 1 && w == 2) {                                 // SentencePiece { 1 piece, 2 score, 3 type }
      piece pc = {0, 0, 0.f, T_NORMAL}; const uint8_t *q2 = b, *e2 = b + bl, *b2; int f2, w2, bl2; uint64_t v2;
      while (next_field(&q2, e2, &f2, &w2, &v2, &b2, &bl2) > 0) {
        if (f2 == 1 && w2 == 2) { pc.s = b2; pc.len = bl2; } else if (f2 == 2 && w2 == 5) memcpy(&pc.score, b2, 4); else if (f2 == 3 && w2 == 0) pc.type = (int)v2;
      }
      if (m->n == cap) { cap *= 2; m->p = realloc(m->p, sizeof(piece) * cap); }
      m->p[m->n++] = pc;
    } else if (fl == 2 && w == 2) {                          // TrainerSpec: 3 model_type, 35 byte_fallback, 40 unk, 41 bos, 42 eos
      const uint8_t *q2 = b, *e2 = b + bl, *b2; int f2, w2, bl2; uint64_t v2;
      while (next_field(&q2, e2, &f2, &w2, &v2, &b2, &bl2) > 0) {
        if (w2 != 0) continue;
        if (f2 == 3 && v2 != 2) { fprintf(stderr, "spm: model_type %d is not BPE\n", (int)v2); goto no; }
        if (f2 == 35) m->byte_fallback = (int)v2; else if (f2 == 40) m->unk = (int)v2; else if (f2 == 41) m->bos = (int)v2; else if (f2 == 42) m->eos = (int)v2;
      }
    } else if (fl == 3 && w == 2) {                          // NormalizerSpec: 1 name, 2 charsmap, 3 add_dummy_prefix, 5 escape_whitespaces
      const uint8_t *q2 = b, *e2 = b + bl, *b2; int f2, w2, bl2; uint64_t v2;
      while (next_field(&q2, e2, &f2, &w2, &v2, &b2, &bl2) > 0) {
        if (f2 == 1 && w2 == 2 && !(bl2 == 8 && !memcmp(b2, "identity", 8))) { fprintf(stderr, "spm: normalizer '%.*s' not supported (identity only)\n", bl2, b2); goto no; }
        if (f2 == 4 && w2 == 0 && v2) { fprintf(stderr, "spm: remove_extra_whitespaces not supported\n"); goto no; }
        if (f2 == 3 && w2 == 0) m->add_dummy_prefix = (int)v2; else if (f2 == 5 && w2 == 0) m->escape_ws = (int)v2;
      }
    }
  }
  if (!m->n) { fprintf(stderr, "%s: no tokens in it\n", path); goto no; }
  uint32_t hs = 1; while (hs < (uint32_t)m->n * 2) hs <<= 1; m->hmask = hs - 1; m->ht = malloc(sizeof(int32_t) * hs); memset(m->ht, 0xff, sizeof(int32_t) * hs);
  for (int i = 0; i < 256; ++i) m->byte_id[i] = -1;
  m->ctr = 1024; m->tr = malloc(sizeof(tnode) * m->ctr); m->tr[0] = (tnode){-1, -1, -1, 0}; m->ntr = 1;
  for (int i = 0; i < m->n; ++i) {
    piece *pc = &m->p[i];
    if (pc->type == T_NORMAL || pc->type == T_USER || pc->type == T_UNUSED) {
      uint32_t h = hsh(pc->s, pc->len) & m->hmask; while (m->ht[h] >= 0) h = (h + 1) & m->hmask; m->ht[h] = i;
    }
    if (pc->type == T_BYTE && pc->len == 6 && !memcmp(pc->s, "<0x", 3)) m->byte_id[strtol((const char *)pc->s + 3, NULL, 16) & 255] = i;
    if (pc->type == T_USER) { int nd = 0; for (int k = 0; k < pc->len; ++k) nd = trie_child(m, nd, pc->s[k], 1); m->tr[nd].id = i; }
  }
  return m;
no:
  spm_free(m); return NULL;
}
static int one_char_len(uint8_t c) { return "\1\1\1\1\1\1\1\1\1\1\1\1\2\2\3\4"[c >> 4]; }
typedef struct { int left, right, size; float score; } spair;
static int pair_less(const spair *a, const spair *b) { return a->score != b->score ? a->score < b->score : a->left > b->left; }   // max-heap order
static void heap_push(spair *h, int *n, spair x) { int i = (*n)++; h[i] = x; while (i) { int p = (i - 1) / 2; if (!pair_less(&h[p], &h[i])) break; spair t = h[p]; h[p] = h[i]; h[i] = t; i = p; } }
static spair heap_pop(spair *h, int *n) {
  spair top = h[0]; h[0] = h[--(*n)]; int i = 0;
  for (;;) { int l = 2 * i + 1, r = l + 1, b = i; if (l < *n && pair_less(&h[b], &h[l])) b = l; if (r < *n && pair_less(&h[b], &h[r])) b = r; if (b == i) break; spair t = h[b]; h[b] = h[i]; h[i] = t; i = b; }
  return top;
}
typedef struct { int off, len, prev, next, freeze; } sym;
int spm_encode(const spm *m, const char *text, int tlen, int32_t *ids, int max_ids) {
  // normalize: identity; spaces -> U+2581 (E2 96 81); optional dummy prefix
  uint8_t *nt = malloc((size_t)tlen * 3 + 4); int nl = 0;
  if (m->add_dummy_prefix && tlen > 0) { nt[nl++] = 0xE2; nt[nl++] = 0x96; nt[nl++] = 0x81; }
  for (int i = 0; i < tlen; ++i) { if (m->escape_ws && text[i] == ' ') { nt[nl++] = 0xE2; nt[nl++] = 0x96; nt[nl++] = 0x81; } else nt[nl++] = (uint8_t)text[i]; }
  sym *sy = malloc(sizeof(sym) * (nl + 1)); int ns = 0;
  for (int i = 0; i < nl;) {                                 // split: longest user-defined match, else one UTF-8 char
    int best = 0, nd = 0;
    for (int k = i; k < nl; ++k) { nd = trie_child((spm *)m, nd, nt[k], 0); if (nd < 0) break; if (m->tr[nd].id >= 0) best = k - i + 1; }
    int len = best ? best : one_char_len(nt[i]); if (len > nl - i) len = nl - i;
    sy[ns] = (sym){i, len, ns - 1, -1, best > 0}; if (ns) sy[ns - 1].next = ns; ++ns; i += len;
  }
  spair *hp = malloc(sizeof(spair) * (ns * 2 + 4)); int hn = 0, hcap = ns * 2 + 4;
  #define ADDPAIR(L, R) do { int l_ = (L), r_ = (R); if (l_ >= 0 && r_ >= 0 && !sy[l_].freeze && !sy[r_].freeze) { \
      int id_ = lookup(m, nt + sy[l_].off, sy[l_].len + sy[r_].len); \
      if (id_ >= 0) { if (hn == hcap) { hcap *= 2; hp = realloc(hp, sizeof(spair) * hcap); } heap_push(hp, &hn, (spair){l_, r_, sy[l_].len + sy[r_].len, m->p[id_].score}); } } } while (0)
  for (int i = 1; i < ns; ++i) ADDPAIR(i - 1, i);
  while (hn) {
    spair t = heap_pop(hp, &hn);
    if (!sy[t.left].len || !sy[t.right].len || sy[t.left].len + sy[t.right].len != t.size) continue;
    sy[t.left].len += sy[t.right].len; sy[t.left].next = sy[t.right].next; if (sy[t.right].next >= 0) sy[sy[t.right].next].prev = t.left;
    sy[t.right].len = 0;
    ADDPAIR(sy[t.left].prev, t.left); ADDPAIR(t.left, sy[t.left].next);
  }
  #undef ADDPAIR
  int n = 0;
  for (int i = 0; i >= 0 && ns; i = sy[i].next) {
    int id = lookup(m, nt + sy[i].off, sy[i].len);
    if (id >= 0) { if (n < max_ids) ids[n] = id; ++n; }
    else if (m->byte_fallback) for (int k = 0; k < sy[i].len; ++k) { int b = m->byte_id[nt[sy[i].off + k]]; if (n < max_ids) ids[n] = b >= 0 ? b : m->unk; ++n; }
    else { if (n < max_ids) ids[n] = m->unk; ++n; }
  }
  free(hp); free(sy); free(nt); return n;
}
int spm_bos(const spm *m) { return m->bos; }
int spm_eos(const spm *m) { return m->eos; }
int spm_size(const spm *m) { return m->n; }
int spm_decode(const spm *m, int id, char *out, int cap) {
  if (id < 0 || id >= m->n || cap < 1) return 0;
  const piece *pc = &m->p[id]; int n = 0;
  if (pc->type == T_CONTROL || pc->type == T_UNKNOWN || pc->type == T_UNUSED) return 0;
  if (pc->type == T_BYTE) { out[0] = (char)strtol((const char *)pc->s + 3, NULL, 16); return 1; }
  for (int i = 0; i < pc->len && n < cap; ) {
    if (m->escape_ws && i + 3 <= pc->len && pc->s[i] == 0xE2 && pc->s[i + 1] == 0x96 && pc->s[i + 2] == 0x81) { out[n++] = ' '; i += 3; }
    else out[n++] = (char)pc->s[i++];
  }
  return n;
}
void spm_free(spm *m) { if (!m) return; free(m->raw); free(m->p); free(m->ht); free(m->tr); free(m); }
