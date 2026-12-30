// TEST ONLY: runs the program of mk_elem_test over many passes. s1 = input: int32 {passes, inputs from the buffer (1 or 2), chunks, offset of a, offset of b, offset in the output for the cycles}; s2 = y; [sp+0x40] = p1: 32,768 x 1.0f
#include <stdint.h>
extern void send_chunk_sym(void); extern void finish_sym(void); extern void sync_sym(void); extern void ret_sym(void);
extern void dcache_flush_sym(void *addr, uint64_t bytes);
#define CLOB "t0","t1","t2","t3","t4","t5","t6","a3","a4","a5","a6","a7","ra","memory"
typedef struct { uint64_t ptr, sz; } Chunk;
static inline Chunk get(uint64_t vt, uint32_t i) { uint64_t fn = *(const volatile uint64_t *)(vt + 0x18); register uint64_t a0 __asm__("a0") = i; register uint64_t a1 __asm__("a1"); __asm__ volatile("jalr ra, %2, 0" : "+r"(a0), "=r"(a1) : "r"(fn) : "a2", CLOB); return (Chunk){a0, a1}; }
static inline void put(Chunk c, uint32_t i) { register uint64_t a0 __asm__("a0") = c.ptr; register uint64_t a1 __asm__("a1") = c.sz; register uint64_t a2 __asm__("a2") = i; __asm__ volatile("call send_chunk_sym" : "+r"(a0), "+r"(a1), "+r"(a2) : : CLOB); }
static inline void addr(uint64_t at, uint64_t va) { volatile uint64_t *p = (volatile uint64_t *)at; const uint64_t w0 = p[0], w1 = p[1], m = (1ULL << 37) - 1; p[0] = (w0 & m) | (va << 37); p[1] = (w1 & ~m) | (va >> 27); }
static __attribute__((noinline)) void send(uint64_t vt, uint32_t i, uint64_t va) { Chunk c = get(vt, i); if (va) addr(c.ptr, va); put(c, i); }
static __attribute__((noinline)) void flush(uint64_t a, uint64_t n) { register uint64_t a0 __asm__("a0") = a; register uint64_t a1 __asm__("a1") = n; __asm__ volatile("call dcache_flush_sym" : "+r"(a0), "+r"(a1) : : "a2", CLOB); }
static inline uint64_t cyc(void) { uint64_t c; __asm__ volatile("csrr %0, cycle" : "=r"(c)); return c; }
void body(uint64_t vt, uint64_t in, uint64_t y, uint64_t p1) {
  const int32_t *c = (const int32_t *)in; const int32_t n = c[0], nc = c[2]; const uint64_t a = in + (uint32_t)c[3], b = in + (uint32_t)c[4]; const uint64_t t0 = cyc();
  for (int32_t k = 0; k < n; ++k) { const uint64_t o = (uint64_t)k * 131072; send(vt, 0, 0); send(vt, 1, 0); send(vt, 2, a + o); send(vt, 3, 0); send(vt, 4, b + o); send(vt, 5, 0); if (nc > 7) { send(vt, 6, p1); send(vt, 7, 0); }
    Chunk s = get(vt, (uint32_t)nc - 1); for (uint32_t t = 0; t < 16; ++t) addr(s.ptr + t * 384ull + 128, y + o + t * 8192ull); put(s, (uint32_t)nc - 1); __asm__ volatile("call finish_sym" : : : "a0","a1","a2", CLOB); __asm__ volatile("call sync_sym" : : : "a0","a1","a2", CLOB); }
  uint64_t *l = (uint64_t *)(y + (uint32_t)c[5]); l[0] = cyc() - t0; flush((uint64_t)l, 64);
}
__attribute__((section(".text.entry"), naked)) void _start(void) { __asm__ volatile("mv a0, s0\nmv a1, s1\nmv a2, s2\nld a3, 0x40(sp)\ncall body\ntail ret_sym\n"); }
