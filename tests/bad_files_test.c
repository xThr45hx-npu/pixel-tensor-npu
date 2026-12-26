// bad_files_test.c — damaged files must be refused, never read or written past their end. Needs no NPU.
//   clang -g -O1 -fsanitize=address,undefined -Icore/include -Icommon -Imodels/lfm2_onecall tests/bad_files_test.c core/src/npu_g6_pack.c
//         common/spm_bpe.c models/lfm2_onecall/tok.c -ldl -lm -o bad_files_test
//   ./bad_files_test tok|spm|i4map|rotmap|desc GOOD_FILE [ROUNDS]
// Loads the good file and prints a checksum of what came out, then the same file cut off at ROUNDS places and with ROUNDS random changes.
#include "../core/src/npu_g6.c"
#include "spm_bpe.h"
#include "tok.h"

static uint64_t H; static void mix(const void *p, size_t n) { const uint8_t *b = p; for (size_t i = 0; i < n; ++i) { H ^= b[i]; H *= 1099511628211ull; } }
static size_t P1ROT;   // size of the good rot map's weights
static int use(const char *kind, const char *path, const uint8_t *data, size_t n) {   // 1: accepted. Touches everything the loader hands out
  H = 1469598103934665603ull;
  if (!strcmp(kind, "tok")) {
    lfm_tok *t = tok_load(path); if (!t) return 0;
    for (int i = 0; i < tok_n_vocab(t); ++i) { int l; const char *s = tok_piece(t, i, &l); mix(&l, 4); mix(s, (size_t)l); int c = tok_is_control(t, i); mix(&c, 4); }
    tok_free(t); return 1;
  }
  if (!strcmp(kind, "spm")) {
    spm *m = spm_load(path); if (!m) return 0; int32_t id[256]; const char *s = "The quick brown fox, 1,234 times. \xc3\x84rger \xe6\x97\xa5\xe6\x9c\xac\n\tcode();";
    int k = spm_encode(m, s, (int)strlen(s), id, 256); mix(&k, 4); if (k > 0) mix(id, 4 * (size_t)k); int b = spm_bos(m), e = spm_eos(m); mix(&b, 4); mix(&e, 4); return 1;
  }
  if (!strcmp(kind, "i4map")) {
    g6_i4map *m = g6_i4map_load(path); if (!m) return 0; size_t p1 = g6_i4map_p1_size(m), N = (size_t)g6_i4map_N(m), K = (size_t)g6_i4map_K(m); mix(&p1, 8); mix(&N, 8); mix(&K, 8);
    uint8_t *w = p1 < (64u << 20) && N * K < (64u << 20) ? malloc(p1) : NULL; int8_t *q = w ? malloc(N * K) : NULL; float *s = w ? malloc(4 * N) : NULL;
    if (q && s) { for (size_t i = 0; i < N * K; ++i) q[i] = (int8_t)((i * 7 + i / K) % 16 - 8); for (size_t i = 0; i < N; ++i) s[i] = 1.0f + (float)i; if (!g6_pack_i4(w, m, q, s)) mix(w, p1); }
    free(w); free(q); free(s); return 1;
  }
  if (!strcmp(kind, "rotmap")) { g6_rotmap *m = g6_rotmap_load(path); if (!m) return 0; size_t p1 = g6_rotmap_p1_size(m); mix(&p1, 8); mix(g6_rotmap_d1(m), 2048);
    static uint8_t q[3][1792 * 2048 / 32 * 18 + 18]; uint8_t *w = p1 == P1ROT || !P1ROT ? malloc(p1) : NULL; P1ROT = P1ROT ? P1ROT : p1;   // the expert of LFM2.5-8B: gate, up 1792 x 2048, down 2048 x 1792
    for (int k = 0; k < 3; ++k) for (size_t i = 0; i < sizeof q[k]; ++i) q[k][i] = i % 18 < 2 ? (uint8_t)(i % 18 ? 0x3c : 0) : (uint8_t)(i * 37 + (size_t)k);
    if (w && !g6_pack_rot_expert_q40(w, m, q[0], q[1], q[2])) mix(w, p1); free(w); return 1; }
  if (!strcmp(kind, "desc")) {
    static g6c_port in[T_NI], out[T_NI]; int ni = 0, no = 0; memset(in, 0, sizeof in); memset(out, 0, sizeof out);
    uint8_t *c = malloc(n ? n : 1); memcpy(c, data, n); int r = g6c_desc_io(c, n, in, &ni, out, &no, T_NI); free(c); if (r) return 0;
    mix(in, sizeof(g6c_port) * (size_t)ni); mix(out, sizeof(g6c_port) * (size_t)no); return 1;
  }
  fprintf(stderr, "unknown kind %s\n", kind); exit(2);
}
int main(int argc, char **argv) {
  if (argc < 3) { fprintf(stderr, "usage: %s tok|spm|i4map|rotmap|desc GOOD_FILE [ROUNDS]\n", argv[0]); return 2; }
  const int rounds = argc > 3 ? atoi(argv[3]) : 300; size_t n; uint8_t *d = read_file(argv[2], &n); if (!d) { perror(argv[2]); return 2; }
  if (!use(argv[1], argv[2], d, n)) { printf("%s REFUSED the good file\n", argv[2]); return 1; }
  printf("%s %016llx", argv[1], (unsigned long long)H); fflush(stdout);
  char tmp[600]; snprintf(tmp, sizeof tmp, "%s/bad_files.%d", getenv("TMPDIR") ? getenv("TMPDIR") : "/data/local/tmp", (int)getpid());
  uint64_t x = 88172645463325252ull; int taken = 0; uint8_t *c = malloc(n); if (freopen("/dev/null", "w", stderr) == NULL) return 2;
  for (int r = 0; r < 2 * rounds; ++r) {
    x ^= x << 13; x ^= x >> 7; x ^= x << 17; memcpy(c, d, n); size_t m = n;
    if (r < rounds) m = r < 64 ? (size_t)r % n : (size_t)(x % n);           // cut off: the first 64 bytes one by one, then anywhere
    else for (int k = 0; k < 1 + r % 4; ++k) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; size_t at = (r & 1 ? x % n : x % (n < 4096 ? n : 4096)); c[at] = (uint8_t)(x >> 40); }
    if (strcmp(argv[1], "desc")) { FILE *f = fopen(tmp, "wb"); if (!f || fwrite(c, 1, m, f) != m) return 2; fclose(f); }
    taken += use(argv[1], tmp, c, m);
  }
  unlink(tmp); printf("  %d cut-off and %d changed files: no bad access, %d of them still readable\n", rounds, rounds, taken); return 0;
}
