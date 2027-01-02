// TEST ONLY: jit_kv_test SHELL P0.bin TMPDIR: a chat memory kept as the 4-bit weights of ordinary matrix blocks (kernels/jit/g6_kv.h).
// The weights lie in the INPUT buffer (as a state would), words are written in place one at a time, and after every change the block must give
// double math on the numbers written. keys: scores = q x keys, a word is an output. values: mix = p x values, a word is an input.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "prog.hpp"
#include "g6_gemm_plan.h"
#include "g6_gemm_pack.h"
#include "g6_gemm_gen.hpp"
extern "C" {
#include "g6_kv.h"
#include "npu_g6.h"
#include "../kernels/graph/graph.h"
extern "C" const char *g6_last_error(void) __attribute__((weak));
#define g6_last_error() (g6_last_error ? g6_last_error() : "see the messages above")
}
enum { TAB = 4096, DATA = 65536 };
struct Pl { uint32_t chunk, off, addr, pad; };
static uint32_t at(int sel, size_t b) { return uint32_t(sel) << 30 | uint32_t(b / 4); }
int main(int c, char **v) { if (c < 4) return 2; const std::string shell = v[1], tmp = v[3]; g6_dev *d = g6_open(6); if (!d) return 2; int bad = 0; srand(7); auto rnd = [] { return (rand() / (float)RAND_MAX - .5f) * 4; };
  const uint32_t words = getenv("KV_WORDS") ? atoi(getenv("KV_WORDS")) : 4096;
  const struct { const char *name; uint32_t M, K, N, group; bool keys; } T[] = { {"keys: scores of 24 heads over the words", 24, 1024, words, 32, true}, {"values: mix of 6 heads, 256 each", 6, words, 256, getenv("KV_VGROUP") ? uint32_t(atoi(getenv("KV_VGROUP"))) : 32u, false} };   // values: the scales stay 1, the groups are only there so that no sum of more than 32 words is held in fp16
  for (auto &t : T) { g6_gemm_plan_t p; if (g6_gemm_make_plan_blocks(&p, t.M, t.K, t.N, 4, t.group)) { printf("BAD %s: no plan\n", t.name); bad = 1; continue; }
    jit::Program P; g6::GemmMrowGen g(p); g.build_all(); const uint32_t ga = P.add(g.chunks, p.na_top); P.write(shell, tmp); jit::spit(tmp + "/p0.bin", jit::slurp(v[2]));
    g6_buf *dummy = g6_alloc(d, 4096); g6_prog *pr = g6_load(d, tmp.c_str()); void *b = pr ? g6_bind_buf(d, pr, dummy) : NULL; if (!b) { printf("load: %s\n", g6_last_error()); return 2; }
    const size_t xs = (p.act_in_bytes + 4095) / 4096 * 4096, ws = (size_t(p.total_w_bytes) + 4095) / 4096 * 4096, ys = (p.out_bytes + 131071) / 131072 * 131072, WOFF = DATA + xs;
    g6_buf *in = g6_alloc(d, WOFF + ws + 4096), *out = g6_alloc(d, ys + 4096); memset(in->host, 0, in->size); char *I = (char *)in->host; uint8_t *Wb = (uint8_t *)I + WOFF; g_step *r = (g_step *)(I + 64); Pl *pl = (Pl *)(I + TAB); uint32_t np = 0;
    std::vector<float> X(size_t(t.M) * p.K_pad, 0.f); std::vector<int8_t> Q(size_t(t.N) * p.K_pad, 0); std::vector<float> S(size_t(t.N) * p.groups, 0.f);   // what the memory holds: Q [output][input], S [output][group]
    if (t.keys) { for (uint32_t m = 0; m < t.M; ++m) for (uint32_t k = 0; k < 256; ++k) X[size_t(m) * p.K_pad + (m / 6) * 256 + k] = rnd(); }   // each head's q only in the places of its cached head
    else for (auto &x : X) { x = rnd() * (getenv("KV_XSCALE") ? float(atof(getenv("KV_XSCALE"))) : 1.f); if (const char *e = getenv("KV_XBITS")) { int ex; const float m = std::frexp(x, &ex), sc = float(1 << atoi(e)); x = std::ldexp(std::round(m * sc) / sc, ex); } }   // p about 1: with inputs of about 0.01 the results are 6e-3 off and with 1e-4 they are lost (an absolute floor near 6e-5, RAN 2027-01-02), so the caller scales p up and puts the inverse into the scales. KV_XBITS: p with only that many bits, to see how exactly the NPU takes its inputs
    memcpy(I + DATA, X.data(), X.size() * 4); g6_kv_clear(&p, Wb); if (!t.keys) { g6_kv_scales(&p, Wb, g6_f32_to_f16(1.f)); for (auto &s : S) s = 1.f; }
    r[0].op = G_RUN; r[1].op = G_END; r[0].n[0] = int(ga); r[0].n[1] = int(g.chunks.size()); r[0].n[2] = TAB; for (auto &a : g.patches) pl[np++] = { a.chunk_idx, a.byte_off, a.kind == 1 ? at(0, DATA + a.host_off) : a.kind == 2 ? at(0, WOFF + a.host_off) : at(1, a.host_off), 0 }; r[0].n[3] = int(np);
    auto put = [&](uint32_t w) { if (t.keys) { std::vector<int8_t> q(p.K_pad); std::vector<uint16_t> sc(p.groups); for (uint32_t k = 0; k < t.K; ++k) q[k] = int8_t(rand() / 9 % 16 - 8); for (uint32_t gi = 0; gi < p.groups; ++gi) { sc[gi] = g6_f32_to_f16(.01f + .02f * (rand() / (float)RAND_MAX)); S[size_t(w) * p.groups + gi] = g6_f16_to_f32(sc[gi]); }
        memcpy(&Q[size_t(w) * p.K_pad], q.data(), p.K_pad); return g6_kv_put_output(&p, Wb, w, q.data(), sc.data()); }
      std::vector<int8_t> q(t.N); for (auto &x : q) x = int8_t(rand() / 9 % 16 - 8); for (uint32_t n = 0; n < t.N; ++n) Q[size_t(n) * p.K_pad + w] = q[n]; return g6_kv_put_input(&p, Wb, w, q.data()); };
    double worst = 0, best = 1e9; int fail = 0; const uint32_t steps[] = { 0, 1, 2, 31, 32, 33, 255, 256, 1000, 3071, 3072, 3073, words - 1 }; uint32_t filled = 0;
    auto check = [&](const char *what) { memset(out->host, 0x7f, out->size); g6_flush(in); g6_flush(out); const double s0 = g6_now_ms(); void *q2 = g6_submit(d, b, &in, 1, &out, 1); if (!q2 || g6_wait(q2)) { printf("call failed (%s): %s\n", what, g6_last_error()); fail = 1; return; } best = std::fmin(best, g6_now_ms() - s0); g6_invalidate(out);
      const float *y = (float *)out->host; double er = 0, su = 0; for (uint32_t m = 0; m < t.M; ++m) for (uint32_t n = 0; n < t.N; ++n) { double s = 0; for (uint32_t gi = 0; gi < p.groups; ++gi) { double a = 0; const uint32_t k0 = gi * p.group, k1 = k0 + p.group; for (uint32_t k = k0; k < k1; ++k) a += (double)X[size_t(m) * p.K_pad + k] * Q[size_t(n) * p.K_pad + k]; s += a * S[size_t(n) * p.groups + gi]; } const double e2 = y[size_t(m) * p.N_pad + n] - s; er += e2 * e2; su += s * s; }
      const double rel = su > 0 ? std::sqrt(er / su) : std::sqrt(er); if (getenv("KV_ALL")) printf("   %s: %.1e\n", what, rel); if (!(rel <= worst)) worst = rel; };
    check("empty"); const double empty = worst; worst = 0;
    for (uint32_t w : steps) if (w < words && !fail) { if (put(w)) { puts("put refused"); fail = 1; } ++filled; char nm[32]; snprintf(nm, 32, "word %u", w); check(nm); }
    for (uint32_t w = 0; w < words && !fail; ++w) put(w); if (!fail) check("all words");
    const int ok = !fail && worst < 2e-3 && empty < 1e-6; bad |= !ok; printf("%s %s, %u words: empty memory gives %.1e, worst relative error after a change %.1e | memory %.2f MB, call %.2f ms\n", ok ? "ok " : "BAD", t.name, words, empty, worst, p.total_w_bytes / 1048576., best); fflush(stdout); }
  puts(bad ? "FAILED" : "PASS"); return bad; }
