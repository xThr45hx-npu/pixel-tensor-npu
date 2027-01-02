// TEST ONLY: wuse IN.bin -> which part of the weights every step of an exported list uses, and where the list can be cut so that each piece needs less than LIMIT bytes of weights
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include "graph.h"
struct place { uint32_t chunk, off, addr, pad; };
int main(int c, char **v) { FILE *f = fopen(v[1], "rb"); fseek(f, 0, SEEK_END); long n = ftell(f); rewind(f); char *b = malloc((size_t)n); fread(b, 1, (size_t)n, f); const double limit = c > 2 ? atof(v[2]) : 1.9e9;
  const struct g_step *s = (const struct g_step *)(b + 64); int k = 0, back = 0, takes = 0; uint64_t top = 0, cut_from = 0; int cuts = 0; printf("step record: %zu bytes\n", sizeof *s);
  for (; s[k].op != G_END; ++k) { uint64_t lo = ~0ull, hi = 0; if (s[k].op == G_RUN) { const struct place *p = (const struct place *)(b + (uint32_t)s[k].n[2]); for (int i = 0; i < s[k].n[3]; ++i) if (p[i].addr >> 30 == 2) { const uint64_t a = (uint64_t)(p[i].addr & 0x3fffffffu) << 6; if (a < lo) lo = a; if (a > hi) hi = a; } }
    else if (s[k].op == G_TAKE && s[k].b >> 30 == 1 && s[k].n[2]) { lo = hi = (uint64_t)(s[k].b & 0x3fffffffu) << 6; if (takes++ < 3) printf("step %d takes rows from a packed table at weights byte %llu (kind %d)\n", k, (unsigned long long)lo, s[k].n[2]); }
    if (hi == 0 && lo == ~0ull) continue; if (lo < top) { if (back++ < 2) printf("step %d uses weights at %llu, below the highest so far %llu\n", k, (unsigned long long)lo, (unsigned long long)top); } if (hi > top) top = hi;
    if (!back && (double)(hi - cut_from) > limit) { printf("cut %d before step %d: weights from byte %llu (piece before it: %.0f MB)\n", ++cuts, k, (unsigned long long)lo, (double)(lo - cut_from) / 1e6); cut_from = lo; } }   /* cuts only make sense while the weights lie in the order of their use */
  printf("%d steps, highest weight address used %llu (%.0f MB), %d steps reach back, %d table lookups\n", k, (unsigned long long)top, (double)top / 1e6, back, takes); return 0; }
