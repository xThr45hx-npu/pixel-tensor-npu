// The control-core loop of the JIT: works through the list of kernels/graph/graph.h. G_RUN sends a block to the matrix part (consecutive chunks of p2 with their own start and end, written while the model loads; the same block can run many times
// with other addresses), everything else is a simple step here (kernels/graph/ops_graph.c). s1 = input 0 with the list, s2 = output, [sp+0x40] = weights.
// Addresses of the places: bits 31..30 = 0 input 0, 1 output, 2 weights; the rest = units of 4 bytes, of the weights 64 bytes. n[4] of a G_RUN = bytes of its output (at y) that must not be read from an old cache line.
#include "../graph/graph.h"
#include <stdint.h>
extern void send_chunk_sym(void); extern void finish_sym(void); extern void sync_sym(void); extern void ret_sym(void);
extern void dcache_flush_sym(void *addr, uint64_t bytes);
#define CLOB "t0","t1","t2","t3","t4","t5","t6","a3","a4","a5","a6","a7","ra","memory"
typedef struct { uint64_t ptr, sz; } Chunk;
static inline Chunk get(uint64_t vt, uint32_t i) { uint64_t fn = *(const volatile uint64_t *)(vt + 0x18); register uint64_t a0 __asm__("a0") = i; register uint64_t a1 __asm__("a1"); __asm__ volatile("jalr ra, %2, 0" : "+r"(a0), "=r"(a1) : "r"(fn) : "a2", CLOB); return (Chunk){a0, a1}; }
static inline void put(Chunk c, uint32_t i) { register uint64_t a0 __asm__("a0") = c.ptr; register uint64_t a1 __asm__("a1") = c.sz; register uint64_t a2 __asm__("a2") = i; __asm__ volatile("call send_chunk_sym" : "+r"(a0), "+r"(a1), "+r"(a2) : : CLOB); }
static inline void addr(uint64_t at, uint64_t va) { volatile uint64_t *p = (volatile uint64_t *)at; const uint64_t w0 = p[0], w1 = p[1], m = (1ULL << 37) - 1; p[0] = (w0 & m) | (va << 37); p[1] = (w1 & ~m) | (va >> 27); }
static __attribute__((noinline)) void flush(uint64_t a, uint64_t n) { register uint64_t a0 __asm__("a0") = a; register uint64_t a1 __asm__("a1") = n; __asm__ volatile("call dcache_flush_sym" : "+r"(a0), "+r"(a1) : : "a2", CLOB); }
static inline uint64_t cyc(void) { uint64_t c; __asm__ volatile("csrr %0, cycle" : "=r"(c)); return c; }
struct place { uint32_t chunk, off, addr, pad; };
extern void ops_run(const struct g_step *r, char *in0, char *out, char *p1, long *shift);   // kernels/graph/ops_graph.c, in a place of its own behind the shell (build_p0.sh)
void body(uint64_t vt, uint64_t in, uint64_t y, uint64_t p1) {
  long shift[3] = {0, 0, 0};
  const volatile uint32_t *part = (const volatile uint32_t *)in;   // the first 8 bytes: first step, steps (0 = all). Long lists are worked through in several calls, the NPU's watchdog ends one that takes about 20 seconds
  const struct g_step *r = (const struct g_step *)(in + 64) + part[0], *end = part[1] ? r + part[1] : (const struct g_step *)0;
  for (; r != end && r->op != G_END; ++r) {
    if (r->op != G_RUN) { ops_run(r, (char *)in, (char *)y, (char *)p1, shift); continue; }
    const struct place *p = (const struct place *)(in + (uint32_t)r->n[2]), *e = p + r->n[3];
    for (uint32_t c = 0; c < (uint32_t)r->n[1]; ++c) { const uint32_t i = (uint32_t)r->n[0] + c; Chunk q = get(vt, i); for (; p < e && p->chunk == c; ++p) { const uint32_t s = p->addr >> 30; addr(q.ptr + p->off, s == 2 ? p1 + ((uint64_t)(p->addr & 0x3fffffffu) << 6) : (s == 0 ? in : y) + ((uint64_t)(p->addr & 0x3fffffffu) << 2)); } put(q, i); }
    __asm__ volatile("call finish_sym" : : : "a0","a1","a2", CLOB); __asm__ volatile("call sync_sym" : : : "a0","a1","a2", CLOB);
    if (r->n[4]) flush((r->y >> 31 ? y : in) + ((uint64_t)(r->y & 0x3fffffffu) << 2), (uint64_t)(uint32_t)r->n[4]);
    if (r->log) { uint64_t *l = (uint64_t *)(y + r->log); *l = cyc(); flush((uint64_t)l, 8); } }
}
#ifdef G6_LM
// A program that is a language model for LiteRT-LM, or a part of one (build_p0.sh with LM=1). Inputs: 0 = the numbers of T words (f32; in a later program of a row: whatever the program before it gave out, not
// looked at), 1 = ONE tensor that stays between calls and starts as zeros, 2 = the T words' positions (f32). Output: the logits (last program of a row) or one number.
// The weights start with one header of 1,024 bytes per list of steps. A list is what the engine makes for one word or for T words at once (its input 0); which list a program runs is a number in its own code
// (lm_which, set by the packer). The tensor holds a working copy of every list and behind them the engine's memory with the caches, the same for all lists. A model whose weights do not fit one program file is a row
// of programs: each does its run of steps with its own piece of the weights. Cache rows and masks follow from the positions; a chunk that is not full (positions that do not count on) writes no cache row for the rest.
// Zeros in the tensor = the lists are copied again. Past the end of the context the last program gives the word that ends an answer and nothing is touched.
enum { LM_FIRST = 1, LM_LAST = 2, LM_WORD = 0, LM_POS = 1, LM_ZERO = 2, LM_ROW = 3, LM_END = 4 };   // what to write: the words, their positions, zeros, their cache rows (-1 for a word that is not there), the number of the last word that is there
struct lm { uint64_t magic, list, list_bytes, room, list_at, weights, first, count, flags, mask_at, mask, logits, words, stop, t, sets; struct { uint32_t at; uint16_t kind, n; } set[12]; };   // weights: what to add to the weights' address so that the steps' own addresses fit this piece; room: bytes of all working copies
static const volatile uint64_t lm_which = 0x5157484943484c4dull;
static inline uint64_t call0(uint64_t fn) { register uint64_t a0 __asm__("a0") = fn; __asm__ volatile("jalr ra, %0, 0" : "+r"(a0) : : "a1", "a2", CLOB); return a0; }
void lm(uint64_t vt, uint64_t word, uint64_t out, uint64_t p1, uint64_t io) {
  const uint64_t which = lm_which; const volatile struct lm *h = (const volatile struct lm *)(p1 + which * 1024); const volatile uint64_t *ai = (const volatile uint64_t *)call0(*(const volatile uint64_t *)(io + 8));
  const uint64_t st = ai[2], in = st + 4096 + h->list_at, y = st + 4096 + h->room, fl = h->flags, T = h->t, m = h->mask; const volatile float *pos = (const volatile float *)ai[4], *wd = (const volatile float *)word; volatile float *o = (volatile float *)out;
  const float p0 = pos[0]; const uint64_t n = (uint64_t)p0; uint64_t here = 1; while (here < T && pos[here] == p0 + (float)here) ++here;
  if (n >= m) { if (fl & LM_LAST) { const uint64_t w = h->words; for (uint64_t i = 0; i < w; ++i) o[i] = -1e30f; o[h->stop] = 0.f; flush(out, w * 4); } else { o[0] = 0.f; flush(out, 4); } return; }
  if (fl & LM_FIRST) { volatile uint64_t *s = (volatile uint64_t *)st; const uint64_t nb = h->list_bytes; if (s[which] != h->magic) { const volatile uint64_t *f = (const volatile uint64_t *)(p1 + h->list); volatile uint64_t *t = (volatile uint64_t *)in; for (uint64_t i = 0; i < nb / 8; ++i) t[i] = f[i]; flush(in, nb); s[which] = h->magic; flush(st, 64); }
    const uint64_t k = h->sets; for (uint64_t i = 0; i < k; ++i) { const uint64_t a = in + h->set[i].at, c = h->set[i].n, kd = h->set[i].kind; volatile float *v = (volatile float *)a;
      for (uint64_t j = 0; j < c; ++j) v[j] = kd == LM_WORD ? (j < here ? wd[j] : 0.f) : kd == LM_POS ? (j < here ? pos[j] : 0.f) : kd == LM_ROW ? (j < here ? pos[j] : -1.f) : kd == LM_END ? (float)(here - 1) : 0.f; flush(a, c * 4); }
    volatile float *v = (volatile float *)(in + h->mask_at); for (uint64_t r = 0; r < T; ++r) { const uint64_t see = r < here ? n + r : n; for (uint64_t j = 0; j < m; ++j) v[r * m + j] = j <= see ? 0.f : -__builtin_inff(); } flush(in + h->mask_at, T * m * 4); }
  volatile uint32_t *part = (volatile uint32_t *)in; part[0] = (uint32_t)h->first; part[1] = (uint32_t)h->count; flush(in, 8);
  body(vt, in, y, p1 + h->weights);
  if (fl & LM_LAST) { const volatile float *l = (const volatile float *)(y + h->logits); const uint64_t w = h->words; for (uint64_t i = 0; i < w; ++i) o[i] = l[i]; flush(out, w * 4); } else { o[0] = 1.f; flush(out, 4); } }
__attribute__((section(".text.entry"), naked)) void _start(void) { __asm__ volatile("mv a0, s0\nmv a1, s1\nmv a2, s2\nld a3, 0x40(sp)\nmv a4, s3\ncall lm\ntail ret_sym\n"); }
#else
__attribute__((section(".text.entry"), naked)) void _start(void) { __asm__ volatile("mv a0, s0\nmv a1, s1\nmv a2, s2\nld a3, 0x40(sp)\ncall body\ntail ret_sym\n"); }
#endif
