#include <string>
#include <stdexcept>
#include <cstring>
// g6_jit.cpp — see g6_jit.h
#include <map>
#include <memory>
#include <tuple>
#include "g6_jit.h"
#include "g6_gemm_gen.hpp"
#include "prog.hpp"
#include "rows.hpp"
#include "attention.hpp"
struct Block { unsigned first, n; std::vector<g6_jit_place> p; g6_gemm_plan_t plan; };
struct g6_jit { std::string shell; jit::Program prog; std::vector<std::unique_ptr<Block>> b; std::map<std::tuple<int, unsigned, unsigned, unsigned, unsigned>, int> known; };
static std::string err;
template <class F> static int guard(F &&f) { try { return f(); } catch (const std::exception &e) { err = e.what(); return -1; } }
extern "C" {
const char *g6_jit_error(void) { return err.c_str(); }
g6_jit *g6_jit_new(const char *shell) { auto *j = new g6_jit; j->shell = shell; return j; }
void g6_jit_free(g6_jit *j) { delete j; }
int g6_jit_rows(g6_jit *j, int kind, unsigned per, unsigned head) { return guard([&] { const auto key = std::make_tuple(kind, per, head, 0u, 0u); if (auto i = j->known.find(key); i != j->known.end()) return i->second; gen::need(per >= 32 && per <= 2048 && per % 32 == 0, "rows: 32 to 2,048 values, a multiple of 32"); jit::Rows r;
  switch (kind) { case JIT_ADD: r.add32(per); break; case JIT_MUL: r.mul(per); break; case JIT_SWIGLU: r.swiglu(per); break; case JIT_SQUARES: r.squares(per); break; case JIT_SCALE: r.scale(per); break; case JIT_ROTATE: r.rotate(per / head, head); break; default: throw std::runtime_error("unknown block"); }
  auto b = std::make_unique<Block>(); b->n = unsigned(r.chunks.size()); b->first = j->prog.add(r.chunks, jit::Rows::TOP); for (auto &p : r.places) b->p.push_back({p.chunk, p.off, p.input == 255 ? unsigned(JIT_OUTPUT) : p.input, p.bytes}); j->b.push_back(std::move(b)); return j->known[key] = int(j->b.size()) - 1; }); }
int g6_jit_heads(g6_jit *j, int kind, unsigned T, unsigned rep, unsigned hd) { return guard([&] { const auto key = std::make_tuple(50 + kind, T, rep, hd, 0u); if (auto i = j->known.find(key); i != j->known.end()) return i->second; jit::Rows r; if (kind == JIT_H_ROTATE) r.rotate8(rep, hd); else if (kind == JIT_H_SCORES) r.scores(T, rep, hd); else r.mix(T, rep, hd);
  auto b = std::make_unique<Block>(); b->n = unsigned(r.chunks.size()); b->first = j->prog.add(r.chunks, jit::Rows::TOP); for (auto &p : r.places) b->p.push_back({p.chunk, p.off, p.input == 255 ? unsigned(JIT_OUTPUT) : p.input, p.bytes}); j->b.push_back(std::move(b)); return j->known[key] = int(j->b.size()) - 1; }); }
int g6_jit_matrix(g6_jit *j, unsigned M, unsigned K, unsigned N, unsigned bits) { return g6_jit_matrix_blocks(j, M, K, N, bits, 0); }
int g6_jit_matrix_blocks(g6_jit *j, unsigned M, unsigned K, unsigned N, unsigned bits, unsigned group) { return guard([&] { const auto key = std::make_tuple(100, M, K, N, bits | group << 8); if (auto i = j->known.find(key); i != j->known.end()) return i->second; auto b = std::make_unique<Block>(); gen::need(!g6_gemm_make_plan_blocks(&b->plan, M, K, N, bits, group), "matrix does not fit into one block"); g6::GemmMrowGen g(b->plan); g.build_all();
  b->n = unsigned(g.chunks.size()); b->first = j->prog.add(g.chunks, b->plan.na_top); for (auto &p : g.patches) b->p.push_back({p.chunk_idx, p.byte_off, p.kind == 1 ? 0u : p.kind == 2 ? unsigned(JIT_WEIGHTS) : unsigned(JIT_OUTPUT), p.host_off}); j->b.push_back(std::move(b)); return j->known[key] = int(j->b.size()) - 1; }); }
int g6_jit_attention(g6_jit *j, int kind, unsigned C, unsigned Z, unsigned rep, unsigned W, float scale) { return guard([&] { unsigned sb; memcpy(&sb, &scale, 4); const auto key = std::make_tuple(200 + kind, C, Z, rep << 16 | W, sb); if (auto i = j->known.find(key); i != j->known.end()) return i->second; jit::Att r(C, Z, rep); if (kind == JIT_A_SCORES) r.scores_rows(scale); else if (kind == JIT_A_MIX) r.mix_rows(scale); else if (kind == JIT_A_SCORES_SPREAD) r.scores_spread(W, scale); else r.mix_spread(W, scale);
  auto b = std::make_unique<Block>(); b->n = unsigned(r.chunks.size()); b->first = j->prog.add(r.chunks, r.top()); for (auto &p : r.places) b->p.push_back({p.chunk, p.off, p.input == 255 ? unsigned(JIT_OUTPUT) : p.input, p.bytes}); j->b.push_back(std::move(b)); return j->known[key] = int(j->b.size()) - 1; }); }
const g6_gemm_plan_t *g6_jit_plan(const g6_jit *j, int b) { return &j->b[size_t(b)]->plan; }
void g6_jit_block(const g6_jit *j, int b, unsigned *f, unsigned *n, const g6_jit_place **p, unsigned *np) { const Block &q = *j->b[size_t(b)]; *f = q.first; *n = q.n; *p = q.p.data(); *np = unsigned(q.p.size()); }
int g6_jit_write(g6_jit *j, const char *p0, const char *dir) { return guard([&] { j->prog.write(j->shell, dir); const auto code = jit::slurp(p0); jit::spit(std::string(dir) + "/p0.bin", code);
  /* The description says how long p0 is, and Google's service maps exactly that much (direct access maps the whole file). With more code behind the shell the number has to follow, or the first simple step reads unmapped memory */
  const uint32_t was = (uint32_t)jit::slurp(j->shell + "/p0.bin").size(), now = (uint32_t)code.size();
  if (was != now) { auto d = jit::slurp(std::string(dir) + "/desc.bin"); int hits = 0; size_t at = 0; for (size_t i = 0; i + 4 <= d.size(); i += 4) { uint32_t v; memcpy(&v, d.data() + i, 4); if (v == was) { ++hits; at = i; } } if (hits != 1) throw std::runtime_error("the length of p0 stands " + std::to_string(hits) + " times in the description"); memcpy(d.data() + at, &now, 4); jit::spit(std::string(dir) + "/desc.bin", d); }
  return 0; }); }
}
