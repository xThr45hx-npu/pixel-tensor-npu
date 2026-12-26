// Feeds cut-off and changed copies of a compiled G4 .tflite to libnpu_g4's tflite reader: it may say no, but must never read outside the file.
// Build with the sanitizer, so that a read outside stops the test:
//   cc -g -O1 -fsanitize=address,undefined -fno-sanitize=alignment -I g4/include tests/bad_tflite_test.c g4/src/g4_tflite.c -o bad_tflite_test
//   ./bad_tflite_test file.tflite [rounds]
#include "g4_tflite.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static unsigned long sum;   // everything the reader hands out is read once, as a user would
static void use(const uint8_t *b, size_t n) {
  g4_tfl_prog P[4]; memset(P, 0, sizeof P); sum += g4_tfl_size(b, n);
  int np = g4_tfl_programs(b, n, 0, P, 4);
  for (int i = 0; i < np; i++) { for (size_t k = 0; k < P[i].ndgc; k++) sum += P[i].dgc[k]; for (int e = 0; e < P[i].n_ext; e++) sum += b[P[i].ext_va[e]]; sum += strlen(P[i].name); }
  static const int ty[] = {0, 2, 9, 17}; g4_tfl_tensor t;
  for (int k = 0; k < 4; k++) for (int r = 1; r < 5; r++) if (!g4_tfl_find_const(b, n, 0, ty[k], r, &t)) {
    for (size_t j = 0; j < t.size; j++) sum += ((const uint8_t *)t.data)[j];
    for (int j = 0; j < t.nscale; j++) { float s; memcpy(&s, (const char *)t.scale + 4 * (size_t)j, 4); sum += s > 0; } sum += strlen(t.name); }
}
int main(int argc, char **argv) {
  if (argc < 2) { fprintf(stderr, "usage: bad_tflite_test file.tflite [rounds]\n"); return 2; }
  FILE *f = fopen(argv[1], "rb"); if (!f) { perror(argv[1]); return 2; }
  fseek(f, 0, SEEK_END); size_t n = (size_t)ftell(f); rewind(f); uint8_t *o = malloc(n); if (!o || fread(o, 1, n, f) != n) return 2;
  fclose(f); int rounds = argc > 2 ? atoi(argv[2]) : 200000; long tests = 0;
  use(o, n); printf("the file itself: fine\n"); fflush(stdout);
  for (size_t k = 0; k < n; k += k < 4096 ? 1 : 61) { uint8_t *b = malloc(k ? k : 1); memcpy(b, o, k); use(b, k); free(b); tests++; }     // cut off everywhere
  printf("cut off: fine\n"); fflush(stdout);
  static const uint32_t bad[] = {0, 1, 0x7fffffff, 0x80000000u, 0xffffffffu, 0xfffffff0u, 0x10000, 0xffff}; size_t head = n < 8192 ? n : 8192; srand48(1);
  uint8_t *b = malloc(n);
  for (size_t at = 0; at + 4 <= n; at += at < head ? 1 : 997) for (int v = 0; v < 8; v++) { memcpy(b, o, n); memcpy(b + at, &bad[v], 4); use(b, n); tests++; }   // one bad number
  printf("one bad number: fine\n"); fflush(stdout);
  for (int r = 0; r < rounds; r++) { memcpy(b, o, n); int m = 1 + (int)(lrand48() % 6); while (m--) { size_t at = (size_t)lrand48() % ((lrand48() & 3) ? head < 1200 ? head : 1200 : n); b[at] = (uint8_t)lrand48(); } use(b, n); tests++; }
  printf("random changes: fine\nPASS: %ld damaged files, no read outside (%lu)\n", tests, sum & 1); free(b); free(o); return 0;
}
