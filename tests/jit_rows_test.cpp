// TEST ONLY: jit_rows_test SHELL P0.bin TMPDIR [name of one block]: every block of rows.hpp by itself against double math; time by the clock (slope over passes)
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include "prog.hpp"
#include "rows.hpp"
extern "C" {
#include "npu_g6.h"
#include "../kernels/graph/graph.h"
extern "C" const char *g6_last_error(void) __attribute__((weak));
#define g6_last_error() (g6_last_error ? g6_last_error() : "see the messages above")   // not in every version of the library
}
enum { TAB = 16384, DATA = 262144, SLOTB = 131072 };
struct Pl { uint32_t chunk, off, addr, pad; };
int main(int c, char **v) { if (c < 4) return 2; const std::string shell = v[1], tmp = v[3]; g6_dev *d = g6_open(6); if (!d) return 2; int bad = 0; auto rnd = [] { return (rand() / (float)RAND_MAX - .5f) * 6; }; g6_buf *p1 = g6_alloc(d, 65536);
  struct Case { const char *n; uint32_t per, out; std::function<void(jit::Rows &)> build; std::vector<uint32_t> in; std::function<void(float *const *)> prep; std::function<double(float *const *, uint32_t, uint32_t)> want; };   // in: values of each input in all
  const uint32_t H = 32, HD = 64; auto rep = [](float *p, uint32_t row) { for (uint32_t i = 1; i < 16; ++i) p[row * 16 + i] = p[row * 16]; };
  std::vector<Case> C; for (uint32_t per : {2048u, 256u}) {
    C.push_back({"add", per, per, [=](jit::Rows &r) { r.add32(per); }, {16 * per, 16 * per}, [](float *const *) {}, [=](float *const *x, uint32_t r, uint32_t i) { return (double)x[0][r * per + i] + x[1][r * per + i]; }});
    C.push_back({"multiply", per, per, [=](jit::Rows &r) { r.mul(per); }, {16 * per, 16 * per}, [](float *const *) {}, [=](float *const *x, uint32_t r, uint32_t i) { return (double)x[0][r * per + i] * x[1][r * per + i]; }});
    C.push_back({"SiLU(g) x u", per, per, [=](jit::Rows &r) { r.swiglu(per); }, {16 * per, 16 * per, 256}, [](float *const *x) { for (int i = 0; i < 256; ++i) x[2][i] = 1; }, [=](float *const *x, uint32_t r, uint32_t i) { const double g = x[0][r * per + i]; return g / (1 + std::exp(-g)) * x[1][r * per + i]; }});
    C.push_back({"squares", per, 32, [=](jit::Rows &r) { r.squares(per); }, {16 * per}, [](float *const *) {}, [=](float *const *x, uint32_t r, uint32_t i) { double s = 0; for (uint32_t k = i; k < per; k += 32) s += (double)x[0][r * per + k] * x[0][r * per + k]; return s; }});
    C.push_back({"x * w * r", per, per, [=](jit::Rows &r) { r.scale(per); }, {16 * per, per, 256}, [=](float *const *x) { for (uint32_t r = 0; r < 16; ++r) rep(x[2], r); }, [=](float *const *x, uint32_t r, uint32_t i) { return (double)x[0][r * per + i] * x[1][i] * x[2][r * 16]; }}); }
  for (uint32_t cfg = 0; cfg < 3; ++cfg) { const uint32_t h = cfg == 0 ? H : 8, hd = cfg == 2 ? 32 : HD, n = h * hd; C.push_back({"rotation", n, n, [=](jit::Rows &r) { r.rotate(h, hd); }, {16 * n, 16 * 2 * hd}, [](float *const *) {}, [=](float *const *x, uint32_t r, uint32_t i) { const uint32_t k = i / hd, j = i % hd, f = hd / 2; const float *a = x[0] + r * n + k * hd, *t = x[1] + r * 2 * hd; return j < f ? (double)a[j] * t[j] + (double)a[j + f] * t[f + j] : (double)a[j] * t[2 * f + j - f] + (double)a[j - f] * t[3 * f + j - f]; }}); }
  for (uint32_t cfg = 0; cfg < 3; ++cfg) { const uint32_t rep = cfg == 1 ? 2 : 4, hd = cfg == 1 ? 32 : 64, T = cfg == 2 ? 9 : 16, H = rep * 8, n = hd * H;
    C.push_back({"heads: rotation", n, n, [=](jit::Rows &r) { r.rotate8(rep, hd); }, {16 * n, 256 * hd}, [=](float *const *x) { for (uint32_t i = 0; i < 32 * hd; ++i) for (int l = 7; l >= 0; --l) x[1][i * 8 + uint32_t(l)] = x[1][i * 8]; }, [=](float *const *x, uint32_t r, uint32_t i) { const uint32_t d = i / H, l = i % H, f = hd / 2; const float *a = x[0] + r * n, *t = x[1] + r * 16 * hd; return d < f ? (double)a[i] * t[d * 8] + (double)a[(d + f) * H + l] * t[(f + d) * 8] : (double)a[i] * t[(2 * f + d - f) * 8] + (double)a[(d - f) * H + l] * t[(3 * f + d - f) * 8]; }});
    C.push_back({"heads: q x k", n, T * H, [=](jit::Rows &r) { r.scores(T, rep, hd); }, {16 * n, T * hd * 8}, [](float *const *) {}, [=](float *const *x, uint32_t r, uint32_t i) { const uint32_t j = i / H, l = i % H; double s = 0; for (uint32_t d = 0; d < hd; ++d) s += (double)x[0][r * n + d * H + l] * x[1][(j * hd + d) * 8 + l % 8]; return s / std::sqrt((double)hd); }});
    C.push_back({"heads: p x v", T * H, n, [=](jit::Rows &r) { r.mix(T, rep, hd); }, {16 * T * H, T * hd * 8}, [](float *const *) {}, [=](float *const *x, uint32_t r, uint32_t i) { const uint32_t d = i / H, l = i % H; double s = 0; for (uint32_t j = 0; j < T; ++j) s += (double)x[0][r * T * H + j * H + l] * x[1][(j * hd + d) * 8 + l % 8]; return s; }}); }
  for (auto &k : C) { if (c > 4 && !strstr(k.n, v[4])) continue; srand(9); jit::Rows r; k.build(r); jit::Program P; const uint32_t f = P.add(r.chunks, jit::Rows::TOP); P.write(shell, tmp); jit::spit(tmp + "/p0.bin", jit::slurp(v[2])); g6_prog *pr = g6_load(d, tmp.c_str()); void *b = pr ? g6_bind_buf(d, pr, p1) : NULL; if (!b) { printf("load: %s\n", g6_last_error()); return 2; }
    enum { MAXP = 33 }; g6_buf *in = g6_alloc(d, DATA + 3 * SLOTB), *out = g6_alloc(d, SLOTB + 4096); char *I = (char *)in->host; memset(I, 0, in->size); float *x[3]; for (int i = 0; i < 3; ++i) { x[i] = (float *)(I + DATA + i * SLOTB); for (int j = 0; j < SLOTB / 4; ++j) x[i][j] = rnd() * (rand() % 20 ? 1.f : rand() % 2 ? 1e-5f : 0.f); } k.prep(x);
    g_step *ru = (g_step *)(I + 64); Pl *pl = (Pl *)(I + TAB); uint32_t np = 0; for (auto &a : r.places) pl[np++] = { a.chunk, a.off, a.input == 255 ? 1u << 30 | a.bytes / 4 : uint32_t(DATA + a.input * SLOTB + a.bytes) / 4, 0 }; for (int i = 0; i < MAXP; ++i) { ru[i].op = G_RUN; ru[i].n[0] = int(f); ru[i].n[1] = int(r.chunks.size()); ru[i].n[2] = TAB; ru[i].n[3] = int(np); }
    double t[2] = {1e9, 1e9}; int fail = 0; for (int m = 0; m < 2 && !fail; ++m) { for (int i = 0; i < MAXP; ++i) ru[i].op = G_RUN; ru[m ? MAXP : 1].op = G_END; memset(out->host, 0x7f, out->size); g6_flush(in); g6_flush(out); for (int q = 0; q < 40; ++q) { const double s = g6_now_ms(); void *w = g6_submit(d, b, &in, 1, &out, 1); if (!w || g6_wait(w)) { printf("%-12s call failed: %s\n", k.n, g6_last_error()); fail = 1; break; } t[m] = std::fmin(t[m], g6_now_ms() - s); } } g6_invalidate(out);
    double er = 0, su = 0; int first = -1; const float *y = (const float *)out->host; for (uint32_t a = 0; a < 16; ++a) for (uint32_t i = 0; i < k.out; ++i) { const double w = k.want(x, a, i), e = y[a * k.out + i] - w; er += e * e; su += w * w; if (first < 0 && !(std::fabs(e) < 0.02 * (std::fabs(w) + 0.1))) first = int(a * k.out + i); } const double rel = std::sqrt(er / su); const int ok = !fail && rel < 1.5e-3; bad |= !ok;
    printf("%s %-15s 16 x %4u: relative error %.1e, %.1f us per pass", ok ? "ok " : "BAD", k.n, k.per, rel, (t[1] - t[0]) / (MAXP - 1) * 1000); if (getenv("SHOW")) { int m = 0; for (uint32_t a = 0; a < 16; ++a) for (uint32_t i = 0; i < k.out; ++i) { const double w = k.want(x, a, i), e = y[a * k.out + i] - w; if (std::fabs(e) > 0.05 && m++ < 14) printf("\n   row %u place %u: NPU %.4f right %.4f off by %.4f", a, i, y[a * k.out + i], w, e); } printf("\n   %d places off by more than 0.05", m); }
    if (first >= 0) printf(" | first off: row %d place %d NPU %.4f right %.4f", first / (int)k.out, first % (int)k.out, y[first], k.want(x, uint32_t(first) / k.out, uint32_t(first) % k.out)); puts(""); fflush(stdout); g6_unbind(d, b); g6_unload(d, pr); g6_buf_free(in); g6_buf_free(out); if (fail) break; }
  puts(bad ? "FAILED" : "PASS"); return bad; }
