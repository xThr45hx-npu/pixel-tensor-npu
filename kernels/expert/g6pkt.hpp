// SPDX-License-Identifier: Apache-2.0
// Table-driven Tensor G6 (santafe_a0) instruction packet codec: every bit of a packet belongs to a named field.
// Own code. The field order, names and widths of the TensorOp, 0x980, 0x5c0, 0x400, 0x440/0x480, 0x4c0, 0x500, 0x3c0,
// 0x700, 0x6c0, 0x940, 0x9c0 and 0xa40 packets and the packet sizes are taken from FreeTPU (freesilicon/freetpu,
// Apache-2.0): freetile/src/edgetpu_gemm_packets.cpp, freetile/src/edgetpu_packets.cpp,
// libfreetpu/tests/malibu_stream_model.hpp, docs/isa-gemm/tensor_g6_gemm_packets.md, docs/isa-dma/dma_ttu_bitfields.md.
// 0x900 / 0x680 / 0x640 sub-fields: own reading, see NOTES.md.
#pragma once
#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <vector>
namespace g6 {
using Bytes = std::vector<uint8_t>;
struct Field { std::string name; uint32_t w; bool s; size_t at; };
struct Schema { std::vector<Field> f; size_t bits = 0; size_t bytes = 0;
  void u(const std::string &n, uint32_t w) { f.push_back({n, w, false, bits}); bits += w; }
  void s(const std::string &n, uint32_t w) { f.push_back({n, w, true, bits}); bits += w; } };
inline uint64_t get(const uint8_t *b, size_t lo, uint32_t w) { uint64_t v = 0; for (uint32_t i = 0; i < w; ++i) v |= uint64_t((b[(lo + i) / 8] >> ((lo + i) % 8)) & 1) << i; return v; }
inline void put(uint8_t *b, size_t lo, uint32_t w, uint64_t v) { for (uint32_t i = 0; i < w; ++i) { uint8_t m = uint8_t(1u << ((lo + i) % 8)); if ((v >> i) & 1) b[(lo + i) / 8] |= m; else b[(lo + i) / 8] &= uint8_t(~m); } }
inline int64_t sext(uint64_t v, uint32_t w) { return w < 64 && ((v >> (w - 1)) & 1) ? int64_t(v | (~uint64_t(0) << w)) : int64_t(v); }

struct Tv { uint32_t n, a, l; bool ring = true, pro = false; uint32_t pb = 0, tm = 0, bb = 0; };
inline void trav(Schema &c, const std::string &p, const Tv &t) {
  c.u(p + ".base", t.a);
  for (uint32_t i = 0; i < t.n; ++i) { c.s(p + ".stride" + std::to_string(i), t.a + 1); c.u(p + ".trip" + std::to_string(i), t.a); }
  c.u(p + ".affects", t.n);
  if (t.ring) { c.u(p + ".ring_loop", t.l); c.u(p + ".ring_size", t.a); c.u(p + ".unk", 1); }
  c.u(p + ".last_trip", t.a); c.u(p + ".last_loop", t.l); c.u(p + ".last_skip", t.a);
  if (t.pro) { c.u(p + ".pro_en", 1); c.u(p + ".pro_loop", t.l); for (int i = 0; i < 4; ++i) c.u(p + ".pro_addr" + std::to_string(i), t.a); }
  if (t.pb) c.u(p + ".pro_bytes_m1", t.pb);
  if (t.bb) { c.u(p + ".tail_mask", t.tm); c.u(p + ".tail_bytes_m1", t.bb); c.u(p + ".beat_bytes_m1", t.bb); } }
inline void prod(Schema &c, const std::string &p, uint32_t l) { c.u(p + ".en", 1); c.u(p + ".loop", l); }
inline void watch(Schema &c, const std::string &p, uint32_t n, uint32_t l, uint32_t sub, bool side) {
  for (uint32_t i = 0; i < n; ++i) { std::string q = p + std::to_string(i); c.u(q + ".flag", 5); if (sub) c.u(q + ".unk", 1); c.u(q + ".loop", l); c.s(q + ".target", 25); c.u(q + ".inc", 25); c.u(q + ".en", 1); if (sub) c.u(q + ".core", sub); if (side) c.u(q + ".dst", 1); } }
inline void thead(Schema &c) { c.u("pred", 5); c.u("flag", 1); c.u("op", 6); c.u("tiles", 16); c.u("ovr", 11); c.u("rsv39", 9); c.u("seq", 20); c.u("basereg", 8); c.u("delta", 1); }
inline void shead(Schema &c) { c.u("pred", 5); c.u("flag", 1); c.u("op", 6); c.u("seq", 20); }

inline const Schema *schema(uint32_t tag) {
  static std::map<uint32_t, Schema> M;
  if (M.empty()) {
    for (uint32_t t : {0x040u, 0x100u, 0x1c0u, 0x200u, 0x240u, 0x300u}) { Schema c; thead(c); for (int i = 0; i < 8; ++i) c.u("trip" + std::to_string(i), 14); c.u("last_trip", 14); c.u("last_loop", 3);
      trav(c, "act", {8, 20, 3, true, false, 0, 8, 4}); trav(c, "out", {8, 20, 3, true, false, 0, 8, 20}); trav(c, "wgt", {8, 20, 3}); trav(c, "acc", {8, 12, 3});
      prod(c, "p_out", 4); prod(c, "p_wgt", 4); prod(c, "p_acc", 4); prod(c, "p_act", 4); watch(c, "w", 6, 3, 3, false);
      c.u("m2200", 1); c.u("m2201", 7); c.u("m2208", 10); c.u("m2218", 1); c.u("m2219", 1); c.u("m2220", 2); c.u("m2222", 1); c.u("m2223", 3); c.u("m2226", 1); c.u("cores", 6); c.u("m2233", 3);
      c.u("act_type", 3); c.u("wgt_type", 3); c.u("m2242", 1); c.u("elem_mode", 4); c.u("m2247", 1); c.u("wgt_zp", 16); c.u("act_zp", 16); c.u("m2280", 6); c.u("m2286", 6); c.u("m2292", 6); c.u("m2298", 1);
      c.u("loop_depth", 3); c.u("reduce_mask", 8); c.u("cells_a_m1", 5); c.u("cells_b_m1", 5); c.u("m2320", 1); c.u("act_short1", 1); c.u("wgt_short1", 1); c.u("m2323", 1); c.u("m2324", 32); c.u("m2356", 3); c.u("m2359", 3); c.u("m2362", 4); c.u("m2366", 1); c.u("m2367", 3);
      c.u("out_type", 3); c.u("scale", 32); c.u("rsv2405", 1); c.u("clamp_max", 32); c.u("rsv2438", 5); c.u("clamp_min", 32); c.u("rsv2475", 5); c.u("offset", 32); c.u("out_zp", 16); c.u("has_bias", 1); c.u("m2529", 3); c.bytes = 320; M[t] = c; }
    { Schema c; shead(c); c.u("kind", 2); trav(c, "sm", {5, 13, 3, true, true, 6, 5, 6}); prod(c, "pa", 3); prod(c, "pb", 3); watch(c, "w", 2, 3, 0, false); c.u("c438", 25); c.u("channels", 6); c.u("targets", 17); c.u("m486", 12); c.u("u8_to_bf16", 1); c.u("unpack_zp", 8); c.u("m507", 4); c.bytes = 64; M[0x980] = c; }
    { Schema c; thead(c); trav(c, "src", {5, 20, 3, true, false, 0, 5, 20}); trav(c, "dst", {5, 20, 3, true, false, 0, 5, 20}); c.u("m761", 1); prod(c, "ps", 3); prod(c, "pd", 3); watch(c, "w", 16, 3, 3, true); c.u("m1794", 1); c.u("mask1795", 32); c.u("m1827", 1); c.bytes = 272; M[0x5c0] = c; }
    { Schema c; thead(c); trav(c, "src", {4, 20, 2, true, true, 20, 4, 20}); c.u("m477", 1); prod(c, "pa", 3); prod(c, "pb", 3); watch(c, "w", 8, 2, 3, true); c.u("channels", 6); c.u("targets", 17); c.bytes = 128; M[0x400] = c; }
    for (uint32_t t : {0x440u, 0x480u}) { Schema c; thead(c); trav(c, "dst", {4, 20, 2, true, true, 20, 4, 20}); c.u("m477", 1); prod(c, "p", 3); watch(c, "w", 8, 2, 3, true); c.u("channels", 6); c.u("to_wide", 1); c.u("filt_a0", 4); c.u("filt_a1", 4); c.u("filt_b0", 24); c.u("filt_b1", 24); c.u("filt_b2", 24); c.u("cores", 6); c.bytes = 144; M[t] = c; }
    const uint32_t cw[7] = {4, 7, 7, 5, 4, 5, 5};
    { Schema c; thead(c); trav(c, "src", {6, 20, 3, true, true, 20, 6, 20}); trav(c, "dst", {4, 12, 2, true, true, 7, 4, 7}); c.u("m799", 1); prod(c, "p", 3); watch(c, "w", 8, 3, 3, true); for (int i = 0; i < 7; ++i) c.u("cell" + std::to_string(i), cw[i]); c.u("cell_tail", 32); c.u("conv", 2); c.u("zp", 8); c.u("m1395", 4); c.u("cores", 6); c.bytes = 176; M[0x4c0] = c; }
    { Schema c; thead(c); trav(c, "src", {4, 18, 2}); trav(c, "dst", {6, 18, 3, true, true}); c.u("m689", 1); prod(c, "p", 3); watch(c, "w", 8, 3, 3, true); c.u("m1206", 1); for (int i = 0; i < 7; ++i) c.u("cell" + std::to_string(i), cw[i]); c.u("cores", 6); c.bytes = 160; M[0x500] = c; }
    { Schema c; thead(c); trav(c, "src", {4, 20, 2, true, false, 0, 4, 20}); trav(c, "dst", {4, 20, 2, true, false, 0, 4, 20}); c.u("m671", 1); prod(c, "ps", 3); prod(c, "pd", 3); watch(c, "ws", 10, 2, 3, false); watch(c, "wd", 10, 2, 3, false); c.u("m1920", 1); c.u("m1921", 3); c.u("fill0", 8); c.u("fill1", 8); c.u("m1940", 31); c.bytes = 256; M[0x3c0] = c; }
    { Schema c; thead(c); trav(c, "tt", {8, 26, 3, false}); c.u("cores", 6); c.bytes = 80; M[0x700] = c; }
    { Schema c; c.u("pred", 5); c.u("flag", 1); c.u("op", 6); c.u("tiles", 16); c.u("seq", 20); c.u("m48", 1); c.u("addr", 18); c.u("m67", 6); c.u("reg", 6); c.u("write", 1); c.u("data", 32); c.u("m112", 8); c.u("cores", 6); c.bytes = 16; M[0x6c0] = c; }
    { Schema c; shead(c); c.u("is_act", 1); trav(c, "sm", {5, 13, 3}); c.u("c232", 4); c.u("sync_flag", 5); c.u("sync_mode", 3); c.s("sync_target", 25); c.u("sync_present", 1); c.u("rsv270", 24); c.u("final", 1); c.bytes = 48; M[0x940] = c; }
    { Schema c; shead(c); c.u("base", 18); for (int i = 0; i < 5; ++i) { c.s("stride" + std::to_string(i), 19); c.u("trip" + std::to_string(i), 18); } c.u("affects", 5); c.u("rsv240", 61); c.u("multi_loop", 3); c.u("rsv304", 2); c.u("last_beat_m1", 6); c.u("first_beat_m1", 6); c.u("rsv318", 37); c.u("rsv355", 37); c.u("channels", 6); c.u("c398", 1); c.u("bytes", 24); c.bytes = 64; M[0x9c0] = c; }
    { Schema c; shead(c); c.u("kind", 3); c.u("rsv35", 2); c.u("dram", 64); for (int i = 0; i < 4; ++i) { c.s("stride" + std::to_string(i), 33); c.u("trip" + std::to_string(i), 32); } c.u("affects", 4); c.u("rsv365", 33); c.u("rsv398", 33); c.u("c431", 4); c.u("prod_bytes_m1", 32); c.u("cons_bytes_m1", 32); for (int i = 0; i < 6; ++i) c.u("dec" + std::to_string(499 + 32 * i), 32); c.u("dec691", 2); c.u("tail", 3); c.bytes = 96; M[0xa40] = c; }
    { Schema c; c.u("pred", 5); c.u("flag", 1); c.u("op", 6); c.u("tiles", 16); c.u("seq", 20); c.u("b48", 16); c.u("engines", 8); c.u("cores", 6); c.u("b78", 18); c.u("b96", 32); c.u("b128", 24); c.u("notify", 1); c.u("b153", 31); c.u("b184", 32); c.u("b216", 32); c.u("b248", 8); c.bytes = 32; M[0x680] = c; }
    { Schema c; c.u("pred", 5); c.u("flag", 1); c.u("op", 6); c.u("tiles", 16); c.u("ovr", 11); c.u("rsv39", 9); c.u("seq", 20); c.u("b68", 8); for (int i = 0; i < 8; ++i) for (int j = 0; j < 5; ++j) c.u("seg" + std::to_string(i) + ".c" + std::to_string(j), 32); for (int i = 0; i < 7; ++i) c.u("thr" + std::to_string(i), 32); c.u("degree", 3); c.u("flags", 8); c.u("cores", 6); c.bytes = 208; M[0x640] = c; }  // spline table, layout: FreeTPU docs/isa-dma/dma_ttu_bitfields.md 10.4
    { Schema c; shead(c); c.u("tiles", 16); for (int i = 0; i < 40; ++i) c.u("x" + std::to_string(48 + 18 * i), 18); c.bytes = 96; M[0x900] = c; }
  }
  auto it = M.find(tag); return it == M.end() ? nullptr : &it->second;
}
inline bool is_top(uint32_t t) { return t == 0x040 || t == 0x100 || t == 0x200 || t == 0x240 || t == 0x300 || t == 0x1c0; }  // 0x300, 0x1c0: elementwise with two operands from narrow memory (seen in SDK programs with ADD; same field layout by the delta registers)

struct Pkt { size_t off; uint32_t tag, seq; bool delta = false; std::vector<std::pair<uint32_t, uint32_t>> regs; Bytes raw, full; };  // full = resolved image (deltas applied)
// Split one chunk. `last` = image of the last TensorOp (carried over chunks). Returns bytes consumed.
// Delta form (bit 76): 25-bit registers over bits [77:], for TensorOps against the last TensorOp (FreeTPU) and, seen in SDK 2.3 programs, also for the tile DMA packets against the last packet of the same opcode (own finding).
using State = std::map<uint32_t, Bytes>;
inline bool has_thead(uint32_t t) { return is_top(t) || t == 0x3c0 || t == 0x400 || t == 0x440 || t == 0x480 || t == 0x4c0 || t == 0x500 || t == 0x5c0 || t == 0x700; }
inline uint32_t family(uint32_t t) { return is_top(t) ? 0x040 : (t == 0x480 || t == 0x400) ? 0x440 : t; }
inline size_t walk(const uint8_t *b, size_t n, State &st, std::vector<Pkt> &out, std::string &err) {
  size_t o = 0;
  while (o < n) {
    uint32_t tag = (b[o] | b[o + 1] << 8) & 0xFC0; const Schema *c = schema(tag);
    if (!c) { char s[80]; snprintf(s, sizeof s, "unknown opcode %03x at %zx", tag, o); err = s; return o; }
    Pkt p; p.off = o; p.tag = tag; size_t sz = c->bytes;
    Bytes &last = st[family(tag)];
    if (has_thead(tag) && ((b[o + 9] >> 4) & 1)) { p.delta = true; uint32_t k = uint32_t(get(b + o, 77, 7)); sz = (12 + 4 * k + 15) / 16 * 16; if (o + sz > n || get(b + o, 84, 12)) { err = "bad delta"; return o; }
      if (last.empty()) { err = "delta without base"; return o; }
      p.full = last; if (p.full.size() < c->bytes) p.full.resize(c->bytes); for (uint32_t i = 0; i < 77; ++i) put(p.full.data(), i, 1, i == 76 ? 0 : get(b + o, i, 1));
      for (uint32_t i = 0; i < k; ++i) { uint32_t r = uint32_t(get(b + o, 96 + 32 * i, 7)), v = uint32_t(get(b + o, 103 + 32 * i, 25)); if (77 + 25 * (r + 1) > p.full.size() * 8) { err = "bad delta register"; return o; } p.regs.push_back({r, v}); put(p.full.data(), 77 + 25 * r, 25, v); }
      for (size_t i = 12 + 4 * k; i < sz; ++i) if (b[o + i]) { err = "delta padding"; return o; } }
    if (o + sz > n) { err = "short"; return o; }
    p.raw.assign(b + o, b + o + sz); if (!p.delta) { p.full = p.raw; }
    if (!p.delta) for (size_t i = c->bits; i < c->bytes * 8; ++i) if (get(p.full.data(), i, 1)) { char s[80]; snprintf(s, sizeof s, "%03x at %zx: padding bit %zu set", tag, o, i); err = s; return o; }
    if (has_thead(tag)) last = p.full;  // the register file is shared by 0x400 / 0x440 / 0x480 and keeps bits past the end of a shorter packet
    if (p.delta) { for (size_t i = c->bits; i < p.full.size() * 8; ++i) put(p.full.data(), i, 1, 0); p.full.resize(c->bytes); }
    for (auto &f : c->f) if (f.name == "seq") p.seq = uint32_t(get(p.full.data(), f.at, f.w));
    out.push_back(p); o += sz;
  }
  return o;
}
}  // namespace g6
