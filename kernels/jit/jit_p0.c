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
__attribute__((section(".text.entry"), naked)) void _start(void) { __asm__ volatile("mv a0, s0\nmv a1, s1\nmv a2, s2\nld a3, 0x40(sp)\ncall body\ntail ret_sym\n"); }
