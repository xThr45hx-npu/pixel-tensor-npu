// Byte-level BPE tokenizer for LFM2 / LFM2.5 (see tok.h). Port of llama.cpp's behaviour for tokenizer.ggml.pre = "lfm2":
// special-token partition (longest text first), llama3 pre-split (unicode.cpp unicode_regex_split_custom_llama3), gpt2 byte
// encoding, ignore_merges (a whole word found in the vocab is one token), BPE by merge rank (lowest first, leftmost on ties),
// unknown symbols fall back to single-byte tokens.
#include "tok.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "unicode_flags.h"

enum { UF_NUMBER = 0x0002, UF_LETTER = 0x0004, UF_MARK = 0x0010 };
enum { T_NORMAL = 1, T_UNKNOWN = 2, T_CONTROL = 3, T_USER = 4, T_UNUSED = 5, T_BYTE = 6 };

typedef struct { const char *s; uint32_t n; int32_t v; } hent;   // hash entry: key bytes, value
typedef struct { hent *e; uint32_t mask; } hmap;

struct lfm_tok {
  char *buf; int n; int32_t bos;
  int qwen;                                         // Qwen3.5 rules instead of LFM2's, see raw_fragment and bpe_word
  const char **text; uint16_t *len; uint8_t *type;   // stored token text (byte-encoded for normal tokens)
  char **piece; int *plen;                          // decoded bytes
  hmap vocab, merges;
  int32_t *special; int nspecial;                   // control / user-defined ids, longest text first
  char benc[256][3]; uint8_t blen[256];             // byte -> gpt2 unicode char (UTF-8)
};

static uint64_t fnv(const char *s, size_t n) { uint64_t h = 1469598103934665603ull; for (size_t i = 0; i < n; ++i) { h ^= (uint8_t)s[i]; h *= 1099511628211ull; } return h; }
static int hinit(hmap *m, uint32_t n) { uint32_t c = 1; while (c < 2 * n) c <<= 1; m->e = calloc(c, sizeof(hent)); m->mask = c - 1; return m->e ? 0 : -1; }
static void hput(hmap *m, const char *s, uint32_t n, int32_t v) {
  for (uint64_t i = fnv(s, n) & m->mask;; i = (i + 1) & m->mask) {
    hent *e = &m->e[i]; if (!e->s) { e->s = s; e->n = n; e->v = v; return; }
    if (e->n == n && !memcmp(e->s, s, n)) return;     // first wins (llama.cpp keeps the first id / rank)
  }
}
static int32_t hget(const hmap *m, const char *s, size_t n) {
  for (uint64_t i = fnv(s, n) & m->mask;; i = (i + 1) & m->mask) {
    const hent *e = &m->e[i]; if (!e->s) return -1; if (e->n == n && !memcmp(e->s, s, n)) return e->v;
  }
}
static int utf8_put(uint32_t c, char *o) {
  if (c < 0x80) { o[0] = (char)c; return 1; }
  if (c < 0x800) { o[0] = (char)(0xC0 | c >> 6); o[1] = (char)(0x80 | (c & 63)); return 2; }
  if (c < 0x10000) { o[0] = (char)(0xE0 | c >> 12); o[1] = (char)(0x80 | ((c >> 6) & 63)); o[2] = (char)(0x80 | (c & 63)); return 3; }
  o[0] = (char)(0xF0 | c >> 18); o[1] = (char)(0x80 | ((c >> 12) & 63)); o[2] = (char)(0x80 | ((c >> 6) & 63)); o[3] = (char)(0x80 | (c & 63)); return 4;
}
static uint32_t utf8_get(const unsigned char *s, size_t n, size_t *adv) {   // llama.cpp unicode_cpt_from_utf8; invalid -> U+FFFD, 1 byte
  const unsigned c = s[0];
  if (c < 0x80) { *adv = 1; return c; }
  if ((c & 0xE0) == 0xC0 && n >= 2 && (s[1] & 0xC0) == 0x80) { *adv = 2; return (c & 31) << 6 | (s[1] & 63); }
  if ((c & 0xF0) == 0xE0 && n >= 3 && (s[1] & 0xC0) == 0x80 && (s[2] & 0xC0) == 0x80) { *adv = 3; return (c & 15) << 12 | (s[1] & 63) << 6 | (s[2] & 63); }
  if ((c & 0xF8) == 0xF0 && n >= 4 && (s[1] & 0xC0) == 0x80 && (s[2] & 0xC0) == 0x80 && (s[3] & 0xC0) == 0x80) { *adv = 4; return (c & 7) << 18 | (s[1] & 63) << 12 | (s[2] & 63) << 6 | (s[3] & 63); }
  *adv = 1; return 0xFFFD;
}
static int u8len(unsigned char c) { return c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1; }   // llama.cpp unicode_len_utf8
static uint16_t uflags(uint32_t c) {                  // category bits; whitespace = 0x100; 0 outside the text
  if (c >= 0x110000) return 0x0001;
  int lo = 0, hi = (int)(sizeof UF_START / sizeof UF_START[0]) - 1;
  while (lo < hi) { int mid = (lo + hi + 1) / 2; if (UF_START[mid] <= c) lo = mid; else hi = mid - 1; }
  uint16_t f = UF_FLAGS[lo];
  for (size_t i = 0; i < sizeof UF_WS / sizeof UF_WS[0]; ++i) if (UF_WS[i] == c) { f |= 0x100; break; }
  return f;
}
static uint32_t lower_ascii(uint32_t c) { return c >= 'A' && c <= 'Z' ? c + 32 : c; }

static int cmp_len_desc(const void *a, const void *b, void *u) { const lfm_tok *t = u; return (int)t->len[*(const int32_t *)b] - (int)t->len[*(const int32_t *)a]; }
static lfm_tok *g_sort_tok;
static int cmp_special(const void *a, const void *b) { return cmp_len_desc(a, b, g_sort_tok); }

lfm_tok *tok_load(const char *path) {
  FILE *f = fopen(path, "rb"); if (!f) return NULL; fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
  lfm_tok *t = calloc(1, sizeof *t); if (!t || n < 20 || !(t->buf = malloc((size_t)n))) { fclose(f); free(t); return NULL; }
  const int whole = fread(t->buf, 1, (size_t)n, f) == (size_t)n; fclose(f);
  if (!whole || (memcmp(t->buf, "LFMTOK1", 8) && memcmp(t->buf, "QWNTOK1", 8))) goto bad;
  t->qwen = t->buf[0] == 'Q';
  const char *p = t->buf + 8, *const end = t->buf + n; uint32_t nt, nm;
#define LEFT(k) ((size_t)(end - p) >= (size_t)(k))    // a cut-off or damaged file is refused, not read past its end
  memcpy(&nt, p, 4); p += 4; if (!nt || nt > (size_t)n / 3) goto bad;   // a token takes at least 3 bytes
  t->text = malloc(sizeof(char *) * nt); t->len = malloc(2 * (size_t)nt); t->type = malloc(nt); t->piece = calloc(nt, sizeof(char *)); t->plen = malloc(sizeof(int) * nt);
  if (!t->text || !t->len || !t->type || !t->piece || !t->plen || hinit(&t->vocab, nt)) goto bad;
  for (uint32_t i = 0; i < nt; ++i) {
    if (!LEFT(3)) goto bad; t->type[i] = (uint8_t)*p++; memcpy(&t->len[i], p, 2); p += 2;
    if (!LEFT(t->len[i])) goto bad; t->text[i] = p; p += t->len[i]; hput(&t->vocab, t->text[i], t->len[i], (int32_t)i);
  }
  if (!LEFT(4)) goto bad; memcpy(&nm, p, 4); p += 4; if (nm > (size_t)n / 2 || hinit(&t->merges, nm)) goto bad;
  for (uint32_t i = 0; i < nm; ++i) { uint16_t l; if (!LEFT(2)) goto bad; memcpy(&l, p, 2); p += 2; if (!LEFT(l)) goto bad; hput(&t->merges, p, l, (int32_t)i); p += l; }
  if (!LEFT(4)) goto bad; memcpy(&t->bos, p, 4); t->n = (int)nt;
#undef LEFT
  // gpt2 bytes_to_unicode
  int bs[256], nb = 0, cs[256]; uint8_t isb[256] = { 0 };
  for (int b = 33; b < 127; ++b) isb[b] = 1; for (int b = 161; b < 173; ++b) isb[b] = 1; for (int b = 174; b < 256; ++b) isb[b] = 1;
  int extra = 0; for (int b = 0; b < 256; ++b) { bs[nb] = b; cs[nb] = isb[b] ? b : 256 + extra++; ++nb; }
  int dec[512]; for (int i = 0; i < 512; ++i) dec[i] = -1;
  for (int i = 0; i < 256; ++i) { t->blen[bs[i]] = (uint8_t)utf8_put((uint32_t)cs[i], t->benc[bs[i]]); dec[cs[i]] = bs[i]; }
  for (uint32_t i = 0; i < nt; ++i) {                 // decoded pieces
    if (t->type[i] != T_NORMAL) { t->piece[i] = (char *)t->text[i]; t->plen[i] = t->len[i]; continue; }
    char *o = malloc(3 * (size_t)t->len[i] + 1); int k = 0;   // an invalid byte becomes U+FFFD, 3 bytes
    size_t q = 0;
    while (q < t->len[i]) { size_t a; uint32_t c = utf8_get((const unsigned char *)t->text[i] + q, t->len[i] - q, &a); q += a; if (c < 512 && dec[c] >= 0) o[k++] = (char)dec[c]; else k += utf8_put(c, o + k); }
    t->piece[i] = o; t->plen[i] = k;
  }
  t->special = malloc(sizeof(int32_t) * nt);
  for (uint32_t i = 0; i < nt; ++i) if (t->type[i] == T_CONTROL || t->type[i] == T_USER || t->type[i] == T_UNKNOWN) t->special[t->nspecial++] = (int32_t)i;
  g_sort_tok = t; qsort(t->special, t->nspecial, sizeof(int32_t), cmp_special);
  return t;
bad:
  tok_free(t); return NULL;                           // t->n is still 0: no pieces to free
}
void tok_free(lfm_tok *t) {
  if (!t) return; for (int i = 0; i < t->n; ++i) if (t->type[i] == T_NORMAL) free(t->piece[i]);
  free(t->piece); free(t->plen); free(t->text); free(t->len); free(t->type); free(t->vocab.e); free(t->merges.e); free(t->special); free(t->buf); free(t);
}
const char *tok_piece(const lfm_tok *t, int32_t id, int *n) { if (id < 0 || id >= t->n) { *n = 0; return ""; } *n = t->plen[id]; return t->piece[id]; }
int tok_is_control(const lfm_tok *t, int32_t id) { return id >= 0 && id < t->n && t->type[id] == T_CONTROL; }
int32_t tok_find(const lfm_tok *t, const char *s) { return hget(&t->vocab, s, strlen(s)); }
int tok_n_vocab(const lfm_tok *t) { return t->n; }
int32_t tok_bos(const lfm_tok *t) { return t->bos; }

// ---- BPE of one byte-encoded word
typedef struct { int prev, next, off, n; } sym;
typedef struct { int rank, left, right, ln, rn; } bigram;
typedef struct { bigram *h; int n, cap; } heap;
static int blt(const bigram *a, const bigram *b) { return a->rank < b->rank || (a->rank == b->rank && a->left < b->left); }
static void hpush(heap *q, bigram b) {
  if (q->n == q->cap) { q->cap = q->cap ? 2 * q->cap : 64; q->h = realloc(q->h, sizeof(bigram) * q->cap); }
  int i = q->n++; q->h[i] = b; while (i && blt(&q->h[i], &q->h[(i - 1) / 2])) { bigram x = q->h[i]; q->h[i] = q->h[(i - 1) / 2]; q->h[(i - 1) / 2] = x; i = (i - 1) / 2; }
}
static bigram hpop(heap *q) {
  bigram top = q->h[0]; q->h[0] = q->h[--q->n]; int i = 0;
  for (;;) { int l = 2 * i + 1, r = l + 1, m = i; if (l < q->n && blt(&q->h[l], &q->h[m])) m = l; if (r < q->n && blt(&q->h[r], &q->h[m])) m = r; if (m == i) break; bigram x = q->h[i]; q->h[i] = q->h[m]; q->h[m] = x; i = m; }
  return top;
}
typedef struct { int32_t *ids; int n, max; } outv;
static void emit(outv *o, int32_t id) { if (o->n < o->max) o->ids[o->n] = id; o->n++; }
static void add_bigram(const lfm_tok *t, const char *w, sym *S, heap *q, int l, int r, char *kb) {
  if (l < 0 || r < 0) return; memcpy(kb, w + S[l].off, S[l].n); kb[S[l].n] = ' '; memcpy(kb + S[l].n + 1, w + S[r].off, S[r].n);
  const int32_t rk = hget(&t->merges, kb, S[l].n + 1 + S[r].n); if (rk < 0) return;
  bigram b = { rk, l, r, S[l].n, S[r].n }; hpush(q, b);
}
static void bpe_word(const lfm_tok *t, const char *w, int wn, outv *o) {
  const int32_t whole = t->qwen ? -1 : hget(&t->vocab, w, wn); if (whole >= 0) { emit(o, whole); return; }   // ignore_merges
  sym *S = malloc(sizeof(sym) * (wn + 1)); int ns = 0; char *kb = malloc(2 * wn + 2); heap q = { 0 };
  for (int off = 0; off < wn;) { int cl = u8len((unsigned char)w[off]); if (cl > wn - off) cl = wn - off; S[ns].off = off; S[ns].n = cl; S[ns].prev = ns - 1; off += cl; S[ns].next = off == wn ? -1 : ns + 1; ++ns; }
  for (int i = 1; i < ns; ++i) add_bigram(t, w, S, &q, i - 1, i, kb);
  while (q.n) {
    const bigram b = hpop(&q); sym *L = &S[b.left], *R = &S[b.right];
    if (L->n == 0 || R->n == 0 || L->n != b.ln || R->n != b.rn || L->next != b.right) continue;   // outdated
    L->n += R->n; R->n = 0; L->next = R->next; if (R->next >= 0) S[R->next].prev = b.left;
    add_bigram(t, w, S, &q, L->prev, b.left, kb); add_bigram(t, w, S, &q, b.left, L->next, kb);
  }
  for (int i = 0; i != -1 && ns; i = S[i].next) {
    if (S[i].n == 0) continue; const int32_t id = hget(&t->vocab, w + S[i].off, S[i].n);
    if (id >= 0) { emit(o, id); continue; }
    for (int j = 0; j < S[i].n; ++j) { const int32_t bid = hget(&t->vocab, w + S[i].off + j, 1); if (bid >= 0) emit(o, bid); }   // byte fallback
  }
  free(q.h); free(kb); free(S);
}
static inline uint32_t cpt_at(const uint32_t *cp, size_t nc, size_t p) { return p < nc ? cp[p] : 0xFFFFFFFFu; }
static inline uint16_t fl_at(const uint16_t *fl, size_t nc, size_t p) { return p < nc ? fl[p] : 0; }
// ---- llama3 pre-split of one raw fragment, then byte encoding + BPE per word. Qwen3.5 differs in two things: marks (\p{M})
// count as letters, and each digit is a word of its own.
static void raw_fragment(const lfm_tok *t, const char *s, size_t n, outv *o) {
  uint32_t *cp = malloc(sizeof(uint32_t) * (n + 1)); size_t nc = 0;
  for (size_t i = 0; i < n;) { if ((unsigned char)s[i] == 0xFF) { ++i; continue; }   /* chat.c: '<' 0xFF '|' = text, not a control token */
    size_t a; cp[nc++] = utf8_get((const unsigned char *)s + i, n - i, &a); i += a; }
  uint16_t *fl = malloc(sizeof(uint16_t) * (nc + 1)); for (size_t i = 0; i < nc; ++i) fl[i] = uflags(cp[i]);
  #define CPT(p) cpt_at(cp, nc, (p))                     // functions, not macros: callers pass ++pos
  #define FL(p) fl_at(fl, nc, (p))
  #define ISWS(f) ((f) & 0x100)
  const uint16_t letter = t->qwen ? UF_LETTER | UF_MARK : UF_LETTER; const size_t digits = t->qwen ? 1 : 3;
  #define ISL(f) ((f) & letter)
  #define ISN(f) ((f) & UF_NUMBER)
  char *wb = malloc(4 * 3 * (nc + 1) + 8); size_t prev = 0;
  #define ADD(end) do { size_t e_ = (end); if (e_ > prev) { int wn = 0; for (size_t k = prev; k < e_; ++k) { char u[4]; int ul = utf8_put(cp[k], u); for (int z = 0; z < ul; ++z) { const uint8_t by = (uint8_t)u[z]; memcpy(wb + wn, t->benc[by], t->blen[by]); wn += t->blen[by]; } } bpe_word(t, wb, wn, o); } prev = e_; } while (0)
  for (size_t pos = 0; pos < nc;) {
    const uint32_t c = cp[pos]; const uint16_t f = fl[pos];
    if (c == '\'' && pos + 1 < nc) {                    // (?i:'s|'t|'re|'ve|'m|'ll|'d)
      const uint32_t c1 = lower_ascii(CPT(pos + 1));
      if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') { ADD(pos + 2); pos += 2; continue; }
      if (pos + 2 < nc) { const uint32_t c2 = lower_ascii(CPT(pos + 2));
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) { ADD(pos + 3); pos += 3; continue; } }
    }
    if (!(c == '\r' || c == '\n' || ISN(f))) {          // [^\r\n\p{L}\p{N}]?\p{L}+
      if (ISL(f) || ISL(FL(pos + 1))) { ++pos; while (ISL(FL(pos))) ++pos; ADD(pos); continue; }
    }
    if (ISN(f)) {                                       // \p{N}{1,3}
      size_t ini = pos; while (ISN(FL(pos))) { if (++pos - ini >= digits) { ADD(pos); ini = pos; } } ADD(pos); continue;
    }
    uint16_t f2 = c == ' ' ? FL(pos + 1) : f;           // <space>?[^\s\p{L}\p{N}]+[\r\n]*
    if (!(ISWS(f2) | ISL(f2) | ISN(f2)) && f) {
      pos += c == ' ';
      while (!(ISWS(f2) | ISL(f2) | ISN(f2)) && f2) f2 = FL(++pos);
      uint32_t c2 = CPT(pos); while (c2 == '\r' || c2 == '\n') c2 = CPT(++pos);
      ADD(pos); continue;
    }
    size_t nw = 0, last_rn = 0;
    while (ISWS(FL(pos + nw))) { const uint32_t c2 = CPT(pos + nw); if (c2 == '\r' || c2 == '\n') last_rn = pos + nw + 1; ++nw; }
    if (last_rn > 0) { pos = last_rn; ADD(pos); continue; }                  // \s*[\r\n]+
    if (nw > 1 && CPT(pos + nw) != 0xFFFFFFFFu) { pos += nw - 1; ADD(pos); continue; }   // \s+(?!\S)
    if (nw > 0) { pos += nw; ADD(pos); continue; }      // \s+
    ADD(++pos);                                         // no match
  }
  free(wb); free(fl); free(cp);
}
int tok_encode(const lfm_tok *t, const char *text, size_t len, int parse_special, int32_t *ids, int max) {
  typedef struct { size_t off, n; int32_t id; } frag;   // id >= 0: special token, else raw text [off, off+n)
  int cap = 64, nf = 1; frag *F = malloc(sizeof(frag) * cap); F[0].off = 0; F[0].n = len; F[0].id = -1;
  for (int si = 0; si < t->nspecial; ++si) {
    const int32_t sid = t->special[si]; if (!parse_special && t->type[sid] == T_CONTROL) continue;
    const char *st = t->text[sid]; const size_t sl = t->len[sid]; if (!sl) continue;
    for (int fi = 0; fi < nf; ++fi) {
      if (F[fi].id >= 0 || F[fi].n < sl) continue;
      const char *base = text + F[fi].off; const char *m = memmem(base, F[fi].n, st, sl); if (!m) continue;
      const size_t pre = (size_t)(m - base), post = F[fi].n - pre - sl;
      if (nf + 2 >= cap) { cap *= 2; F = realloc(F, sizeof(frag) * cap); }
      int add = (pre > 0) + 1;                          // [pre raw] [token] [post raw, examined by the next fi]
      memmove(&F[fi + add + (post > 0)], &F[fi + 1], sizeof(frag) * (nf - fi - 1));
      const size_t off = F[fi].off; int k = fi;
      if (pre) { F[k].off = off; F[k].n = pre; F[k].id = -1; ++k; }
      F[k].off = off + pre; F[k].n = sl; F[k].id = sid; ++k;
      if (post) { F[k].off = off + pre + sl; F[k].n = post; F[k].id = -1; }
      nf += add + (post > 0) - 1; fi = k - 1;           // continue with the post fragment
    }
  }
  outv o = { ids, 0, max };
  for (int fi = 0; fi < nf; ++fi) { if (F[fi].id >= 0) emit(&o, F[fi].id); else if (F[fi].n) raw_fragment(t, text + F[fi].off, F[fi].n, &o); }
  free(F); return o.n;
}
