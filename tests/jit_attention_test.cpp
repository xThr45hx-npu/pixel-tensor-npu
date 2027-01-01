// TEST ONLY: jit_attention_test SHELL P0.bin TMPDIR: the attention blocks of kernels/jit/attention.hpp one by one against double math, several sizes, zeros and tiny values in the data; time by the clock (slope over passes)
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include "prog.hpp"
#include "attention.hpp"
extern "C" {
#include "npu_g6.h"
#include "../kernels/graph/graph.h"
}
struct Pl { uint32_t chunk, off, addr, pad; };
int main(int c, char **v) { if (c < 4) return 2; const std::string shell = v[1], tmp = v[3]; g6_dev *d = g6_open(6); if (!d) return 2; int bad = 0; g6_buf *p1 = g6_alloc(d, 65536); auto rnd = [] { const float x = (rand() / (float)RAND_MAX - .5f) * 3; return rand() % 20 ? x : rand() % 2 ? 1e-5f * x : 0.f; };
  struct S { uint32_t C, Z, rep, W; }; for (const S s : { S{16, 64, 3, 1}, S{256, 64, 3, 1}, S{256, 64, 4, 1}, S{48, 128, 2, 2}, S{224, 128, 2, 1}, S{64, 256, 1, 4}, S{112, 256, 1, 1} }) for (int kind = 0; kind < 4; ++kind) { srand(9); const uint32_t C = s.C, Z = s.Z, L = 8 * s.rep; const bool mix = kind & 1, spread = kind > 1; const uint32_t W = spread ? s.W : 16, M = spread ? 16 * C : C;   // W words of the text, M cached words
    static const char *const N[] = { "scores, rows", "mix, rows", "scores, spread", "mix, spread" }; jit::Att r(C, Z, s.rep); const float scale = mix ? 1.f / 1024 : .125f; try { if (kind == 0) r.scores_rows(scale); if (kind == 1) r.mix_rows(scale); if (kind == 2) r.scores_spread(W, scale); if (kind == 3) r.mix_spread(W, scale); } catch (const std::exception &e) { printf("BAD %s: %s\n", N[kind], e.what()); bad = 1; continue; }
    jit::Program P; const uint32_t f = P.add(r.chunks, r.top()); P.write(shell, tmp); jit::spit(tmp + "/p0.bin", jit::slurp(v[2])); g6_prog *pr = g6_load(d, tmp.c_str()); void *b = pr ? g6_bind_buf(d, pr, p1) : NULL; if (!b) { puts("does not load"); return 2; }
    const size_t na = size_t(W) * (mix ? M : Z) * L, nb = size_t(M) * Z * 8, parts = spread && mix ? 16 : 1, no = size_t(W) * parts * (mix ? Z : M) * L, A = 65536, B = (A + na * 4 + 4095) / 4096 * 4096; g6_buf *in = g6_alloc(d, B + nb * 2 + 131072), *out = g6_alloc(d, no * 4 + 131072); char *I = (char *)in->host; memset(I, 0, B); float *x = (float *)(I + A); __fp16 *k = (__fp16 *)(I + B); for (size_t i = 0; i < na; ++i) x[i] = rnd() * (mix ? 300 : 1); for (size_t i = 0; i < nb; ++i) k[i] = (__fp16)rnd();
    enum { TAB = 16384, MAXP = 9 }; g_step *ru = (g_step *)(I + 64); Pl *pl = (Pl *)(I + TAB); uint32_t np = 0; for (auto &a : r.places) pl[np++] = { a.chunk, a.off, a.input == 255 ? 1u << 30 | a.bytes / 4 : uint32_t((a.input ? B : A) + a.bytes) / 4, 0 }; if (TAB + np * 16 > A) { puts("too many places"); return 2; }
    double t[2] = {1e9, 1e9}; int fail = 0; for (int m = 0; m < 2 && !fail; ++m) { for (int i = 0; i < MAXP; ++i) { ru[i].op = G_RUN; ru[i].n[0] = int(f); ru[i].n[1] = int(r.chunks.size()); ru[i].n[2] = TAB; ru[i].n[3] = int(np); } ru[m ? MAXP : 1].op = G_END; memset(out->host, 0x7f, out->size); g6_flush(in); g6_flush(out); for (int q = 0; q < 12; ++q) { const double z = g6_now_ms(); void *w = g6_submit(d, b, &in, 1, &out, 1); if (!w || g6_wait(w)) { fail = 1; break; } t[m] = std::fmin(t[m], g6_now_ms() - z); } } g6_invalidate(out);
    double er = 0, su = 0; const float *y = (const float *)out->host; for (uint32_t w = 0; w < W && !fail; ++w) for (uint32_t i = 0; i < (mix ? Z : M); ++i) for (uint32_t l = 0; l < L; ++l) { double e = 0, g = 0; if (mix) { for (uint32_t m = 0; m < M; ++m) e += (double)x[(size_t(w) * M + m) * L + l] * k[(size_t(m) * Z + i) * 8 + l % 8]; for (uint32_t q = 0; q < parts; ++q) g += y[((w * parts + q) * size_t(Z) + i) * L + l]; } else { for (uint32_t z = 0; z < Z; ++z) e += (double)x[(w * Z + z) * L + l] * k[(size_t(i) * Z + z) * 8 + l % 8]; g = y[(size_t(w) * M + i) * L + l]; } e *= scale; er += (g - e) * (g - e); su += e * e; }
    const double rel = fail ? 1 : std::sqrt(er / su); const int ok = !fail && rel < 2e-3; bad |= !ok; printf("%s %-15s %2u words, %4u cached, heads of %3u x %2u: %s%.1e off, %.1f us\n", ok ? "ok " : "BAD", N[kind], W, M, Z, L, fail ? "STOPPED " : "", rel, (t[1] - t[0]) / (MAXP - 1) * 1000); fflush(stdout); g6_unbind(d, b); g6_unload(d, pr); g6_buf_free(in); g6_buf_free(out); }
  puts(bad ? "FAILED" : "PASS"); return bad; }
