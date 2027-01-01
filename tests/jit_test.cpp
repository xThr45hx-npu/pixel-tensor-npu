// TEST ONLY: jit_test SHELL P0.bin TMPDIR: programs written in this process (no compiler) and run at once. Matrix blocks of many shapes, then matrix + SiLU x itself as two blocks in one NPU call; against double math on the weights as they were packed.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "prog.hpp"
#include "g6_gemm_plan.h"
#include "g6_gemm_pack.h"
#include "g6_gemm_gen.hpp"
extern "C" {
#include "npu_g6.h"
#include "../kernels/graph/graph.h"
extern "C" const char *g6_last_error(void) __attribute__((weak));
#define g6_last_error() (g6_last_error ? g6_last_error() : "see the messages above")   // not in every version of the library
}
enum { TAB = 4096, DATA = 65536 };
struct Pl { uint32_t chunk, off, addr, pad; };
static uint32_t at(int sel, size_t b) { return uint32_t(sel) << 30 | uint32_t(b / (sel == 2 ? 64 : 4)); }   // places count 4 bytes, those in the weights 64 (kernels/jit/jit_p0.c)
int main(int c, char **v) { if (c < 4) return 2; const std::string shell = v[1], tmp = v[3]; g6_dev *d = g6_open(6); if (!d) return 2; int bad = 0; srand(5); auto rnd = [] { return (rand() / (float)RAND_MAX - .5f) * 4; };
  const struct { uint32_t M, K, N, bits; int chain; uint32_t group = 0; int levels = 0; } T[] = { {1, 256, 256, 4, 0}, {16, 256, 768, 4, 0}, {8, 2048, 1024, 4, 0}, {16, 2048, 6144, 4, 0}, {32, 1792, 2048, 4, 0}, {7, 300, 500, 4, 0}, {16, 2048, 2048, 2, 0}, {32, 2048, 1024, 4, 1},
    // one scale per block of inputs, as in GGUF files: 1-bit (levels 2), ternary (3), Q4_0 (16)
    {1, 256, 256, 2, 0, 128, 2}, {1, 4096, 4096, 2, 0, 128, 2}, {4, 2048, 2048, 2, 0, 128, 2}, {16, 2048, 1024, 2, 0, 128, 2}, {1, 12288, 4096, 2, 0, 128, 2}, {4, 4096, 6144, 2, 0, 128, 2}, {1, 4096, 4096, 2, 0, 64, 3}, {16, 1024, 3072, 2, 0, 64, 3}, {1, 2048, 2048, 4, 0, 32, 16}, {8, 2048, 768, 4, 0, 32, 16},
    // one bit per weight, read as -1 or 0 (levels 1)
    {1, 256, 256, 1, 0, 128, 1}, {1, 2048, 2048, 1, 0, 128, 1}, {4, 2048, 1024, 1, 0, 128, 1}, {1, 4096, 6144, 1, 0, 128, 1}, {16, 2048, 768, 1, 0, 128, 1} };
  for (auto &t : T) { std::vector<float> W(size_t(t.N) * t.K), X(size_t(t.M) * t.K); for (auto &w : W) w = rnd() * .02f; for (auto &x : X) x = rnd(); if (t.group) for (size_t i = 0; i < X.size(); ++i) { const int z = int((i / 128 * 2654435761u >> 9) & 7); if (z < 2) X[i] = 0; else if (z == 2) X[i] *= 1e-6f; else if (!(rand() >> 5 & 7)) X[i] = rand() >> 9 & 1 ? 0.f : X[i] * 1e-7f; }   /* zeros, tiny values and whole blocks of both: some modes of the summing instructions read them as 1 */ std::vector<int8_t> q(size_t(t.N) * t.K + 65536);
    const double t0 = g6_now_ms(); g6_gemm_plan_t p; if (g6_gemm_make_plan_blocks(&p, t.M, t.K, t.N, t.bits, t.group)) { puts("plan"); return 2; } g6_buf *w = g6_alloc(d, (p.total_w_bytes + 4095) / 4096 * 4096); if (!t.group) g6_gemm_pack_f32(&p, W.data(), (uint8_t *)w->host, q.data()); else { std::vector<uint16_t> sc(size_t(t.N) * p.groups); for (auto &x : sc) x = g6_f32_to_f16(.01f + .02f * (rand() / (float)RAND_MAX)); for (size_t i = 0; i < size_t(t.N) * t.K; ++i) q[i] = t.levels == 1 ? -(rand() >> 7 & 1) : t.levels == 2 ? (rand() >> 7 & 1) * 2 - 1 : rand() / 7 % t.levels - t.levels / 2; g6_gemm_pack_q(&p, q.data(), sc.data(), (uint8_t *)w->host); } const double t1 = g6_now_ms();
    jit::Program P; g6::GemmMrowGen g(p); g.build_all(); const uint32_t ga = P.add(g.chunks, p.na_top); jit::Elem e; uint32_t gb = 0; if (t.chain) { e.start(); e.load(1, 0); e.load(2, 1); e.load(3, 2); e.silu_table(0xf); e.mul(jit::slot(0), jit::slot(2), jit::slot(3), false, true, 0xc139999a); e.mul(jit::slot(3), jit::slot(1), jit::OUT, true, false, 0); e.store(20); gb = P.add(e.chunks, jit::TOP); }
    P.write(shell, tmp); jit::spit(tmp + "/p0.bin", jit::slurp(v[2])); g6_prog *pr = g6_load(d, tmp.c_str()); void *b = pr ? g6_bind_buf(d, pr, w) : NULL; const double t2 = g6_now_ms(); if (!b) { printf("load: %s\n", g6_last_error()); return 2; }
    const size_t xs = (p.act_in_bytes + 4095) / 4096 * 4096, ys = (p.out_bytes + 131071) / 131072 * 131072; g6_buf *in = g6_alloc(d, DATA + xs + 131072), *out = g6_alloc(d, 2 * ys + 4096); memset(in->host, 0, in->size); char *I = (char *)in->host; g_step *r = (g_step *)(I + 64); Pl *pl = (Pl *)(I + TAB); uint32_t np = 0;
    for (uint32_t m = 0; m < t.M; ++m) memcpy(I + DATA + size_t(m) * p.K_pad * 4, &X[size_t(m) * t.K], t.K * 4); for (int i = 0; i < 32768; ++i) ((float *)(I + DATA + xs))[i] = 1.f;
    r[0].op = G_RUN; r[t.chain ? 2 : 1].op = G_END; r[0].n[0] = int(ga); r[0].n[1] = int(g.chunks.size()); r[0].n[2] = TAB; for (auto &a : g.patches) pl[np++] = { a.chunk_idx, a.byte_off, a.kind == 1 ? at(0, DATA + a.host_off) : a.kind == 2 ? at(2, a.host_off) : at(1, a.host_off), 0 }; r[0].n[3] = int(np);
    if (t.chain) { r[1].op = G_RUN; r[1].n[0] = int(gb); r[1].n[1] = int(e.chunks.size()); r[1].n[2] = int(TAB + np * 16); for (auto &a : e.places) pl[np++] = { a.chunk, a.off, a.input == 255 ? at(1, ys + a.bytes) : a.input == 2 ? at(0, DATA + xs) : at(1, 0), 0 }; r[1].n[3] = int(np) - r[0].n[3]; }
    memset(out->host, 0x7f, out->size); g6_flush(in); g6_flush(out); g6_flush(w); double best = 1e9; int fail = 0; for (int k = 0; k < 20 && !fail; ++k) { const double s = g6_now_ms(); void *q2 = g6_submit(d, b, &in, 1, &out, 1); if (!q2 || g6_wait(q2)) { printf("call failed: %s\n", g6_last_error()); fail = 1; break; } best = std::fmin(best, g6_now_ms() - s); g6_invalidate(out); }
    if (t.bits == 1 && getenv("JT_PROBE")) { const float *yy = (float *)out->host; const uint32_t NN = t.N < 256 ? t.N : 256;   /* one input at a time: which weights does the NPU read for it? */
      for (int k : {0, 1, 2, 3, 4, 5, 8, 15, 16, 17, 32, 33, 64, 127, 128, 129, 255}) { if ((uint32_t)k >= t.K) continue; memset(I + DATA, 0, size_t(t.M) * p.K_pad * 4); ((float *)(I + DATA))[k] = 1.f; g6_flush(in); void *q2 = g6_submit(d, b, &in, 1, &out, 1); if (!q2 || g6_wait(q2)) { puts("probe call failed"); break; } g6_invalidate(out);
        int ones = 0, best = -1, bm = 1 << 30, worst = -1, wm = -1; for (uint32_t n = 0; n < NN; ++n) ones += std::fabs(yy[n]) > 1e-4f; for (uint32_t k2 = 0; k2 < t.K; ++k2) { int mm = 0; for (uint32_t n = 0; n < NN; ++n) mm += (std::fabs(yy[n]) > 1e-4f) != (q[size_t(n) * t.K + k2] != 0); if (mm < bm) { bm = mm; best = int(k2); } if (mm > wm) { wm = mm; worst = int(k2); } }
        printf("   input %3d: %3d of %u outputs not zero; nearest column of the weights: %4d with %d wrong, farthest %4d with %d | y0..7:", k, ones, NN, best, bm, worst, wm); for (int n = 0; n < 8; ++n) printf(" %.3f", yy[n]); puts(""); }
      for (uint32_t m = 0; m < t.M; ++m) memcpy(I + DATA + size_t(m) * p.K_pad * 4, &X[size_t(m) * t.K], t.K * 4); g6_flush(in); }
    std::vector<float> U(size_t(p.N_pad) * p.K_pad); g6_gemm_unpack_f32(&p, (uint8_t *)w->host, U.data()); double er = 0, su = 0, big = 0; const float *y = (float *)((char *)out->host + (t.chain ? ys : 0)); for (uint32_t m = 0; m < t.M; ++m) for (uint32_t n = 0; n < t.N; n += t.N > 2048 ? 7 : 1) { double s = 0; for (uint32_t k = 0; k < t.K; ++k) s += (double)X[size_t(m) * t.K + k] * U[size_t(n) * p.K_pad + k]; if (t.chain) s = s * s / (1 + std::exp(-s)); const double e2 = std::fabs(y[size_t(m) * p.N_pad + n] - s); if (!(e2 <= big)) big = e2; er += e2 * e2; su += s * s; }
    const double rel = std::sqrt(er / su); const int ok = !fail && rel < 2e-3; bad |= !ok; printf("%s %2u rows, %4u -> %4u, %u-bit%s%s: relative error %.1e | weights packed %.1f ms, program written and loaded %.1f ms | call %.2f ms\n", ok ? "ok " : "BAD", t.M, t.K, t.N, t.bits, t.group ? (", a scale per " + std::to_string(t.group)).c_str() : "", t.chain ? " + SiLU x itself, one call" : "", rel, t1 - t0, t2 - t1, best); fflush(stdout);
    g6_unbind(d, b); g6_unload(d, pr); g6_buf_free(in); g6_buf_free(out); g6_buf_free(w); if (fail) break; }
  puts(bad ? "FAILED" : "PASS"); return bad; }
