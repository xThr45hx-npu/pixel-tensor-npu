// SPDX-License-Identifier: Apache-2.0
// Builds the complete Tensor G6 instruction stream of ONE fully connected layer, one row: f32 [1,K] in, packed int4 / int2 weights, f32 [1,N] out. No Google compiler involved.
// Uses FreeTPU (freesilicon/freetpu, Apache-2.0): packet encoders of freetile/edgetpu_gemm_packets.hpp (0x040 0x240 0x400 0x440 0x480 0x4c0 0x6c0 0x980) and freetile/edgetpu_packets.hpp (0x9c0).
// Own: 0x940 / 0xa40 / 0x900 / 0x680 through the table codec (g6pkt.hpp; layouts of 0x940 / 0xa40 from FreeTPU's docs), the weight format fields of 0x4c0, the schedule and every value below.
// The schedule (order of packets, number of tiles for the conversion, ring sizes) follows what Google's compiler does for 256 x 256, so the result can be compared byte for byte.
#pragma once
#include "g6pkt.hpp"
#include "freetile/edgetpu_gemm_packets.hpp"
#include "freetile/edgetpu_packets.hpp"
#include <cstdlib>
#include <cstring>
#include <stdexcept>
namespace gen {
using namespace freetile; using g6::Bytes;
struct Plan { uint32_t K, N, bits, cores, cells, wbase, obase, rows = 16, ccores = 4; float scale = 1.0f; bool last = true; uint32_t blocks = 1; bool group = false; uint32_t act = 0; uint32_t regs = 0; int zp = -1; bool rowbeat = false;            // regs: base register packets per tile and stage (0 = cores; more = also written for unused cores, so that the packet list fits a compiled file). zp: weight zero point (-1 = half range). rowbeat: 0x4c0 reads one source beat per wide row (FreeTPU #88: 128 B x source bits / 16 for 32 cells) instead of the compiler's form (source beat = destination beat, several rows per beat)
  // cores x cells x 16 tiles = N; narrow memory: activations at 0, weights at wbase (double buffer), outputs at obase
  uint32_t nreg() const { return regs ? regs : cores; } uint32_t zero() const { return zp < 0 ? 1u << (bits - 1) : uint32_t(zp); }
  uint32_t tiles() const { return 16; } uint32_t passes() const { return K / (2 * rows); }     // blocks: output blocks per core one after the other (large N). group: write one partial sum per 128 inputs instead of the whole sum; act: address of the activations. one pass = `rows` wide rows x 2 inputs (the compiler takes 16, for K = 1536 24); ccores = cores for f32 -> fp16 in the even input plan (4, for K = 1536 6)
  uint32_t chunk() const { return cells * 2 * rows * bits / 8; }                 // bytes of one core and pass
  uint32_t out_tile() const { return cores * cells * blocks * (last ? 4 : 2); }  // last layer fp32 to the host, others fp16 for the next layer
  uint32_t weight_bytes() const { return K * N * bits / 8; } };
inline void need(bool ok, const char *m) { if (!ok) throw std::runtime_error(m); }

class Gen { public:
  explicit Gen(const Plan &p) : Gen(std::vector<Plan>{p}) {}
  explicit Gen(std::vector<Plan> l) : L(std::move(l)), P(L.at(0)), prof(santafe_a0_packet_profile()) {
    for (size_t j = 0; j < L.size(); ++j) { L[j].last = j + 1 == L.size(); if (j) need(L[j].K == L[j - 1].N, "output of a layer = input of the next"); check(L[j]); } P = L[0]; need(P.K == 256 || P.K % 512 == 0, "input stage: K = 256 (uneven plan) or a multiple of 512 (even plan)"); }
  void check(const Plan &q) const {
    need(q.bits == 1 || q.bits == 2 || q.bits == 4, "bits"); need(q.bits > 1 || q.rowbeat, "1 bit: only the form with one source beat per wide row is known to run (FreeTPU #88)"); need(q.nreg() >= q.cores && q.nreg() <= 6, "register packets"); need(q.rows >= 2 && q.rows <= 24 && q.K % (2 * q.rows) == 0 && q.passes() >= 2, "K / rows per pass"); need(q.N == q.cores * q.cells * 16 * q.blocks, "N = cores x cells x 16 x blocks"); need(q.cells == 8 || q.cells == 16 || q.cells == 32, "cells"); need(q.cores >= 1 && q.cores <= 6, "cores"); need(q.chunk() % 64 == 0, "weight chunk must be whole 64 B rows");
    const uint32_t we = q.wbase + 2 * q.chunk() * q.cores, oe = q.obase + q.out_tile(); need(q.wbase >= 2 * q.K && q.obase >= 2 * q.K && (oe <= q.wbase || we <= q.obase), "narrow memory overlap"); need(q.out_tile() <= 2048 && (q.out_tile() % 64 == 0 || q.out_tile() < 64), "output burst"); need(std::max(we, oe) <= prof.narrow_memory_bytes && q.K / 256 <= 4096, "narrow memory"); }
  std::vector<Bytes> chunks; uint32_t seq = 0;

  // chunks 0-3: prolog, input DMA, activations as fp16 on every tile
  uint32_t prefix() {
    // Two input plans, both the compiler's: K = 256: 6 cores x 3 values on 15 tiles, the last one short; K = 512, 1024, ...: 16 tiles, 4 cores x 4 values x K/256 turns
    const bool even = P.K % 512 == 0; const uint32_t conv = even ? P.K / 16 : 18, ct = (P.K + conv - 1) / conv, all = 0xffff, ctm = (1u << ct) - 1;
    open(); sync_reg(all, 33); fence(all, FReg); barrier(all, 0xff, true); fence(all, FStart);
    open(); barrier(all, 0xf9, false); if (!even) { sync_reg(ctm, 49); fence(ctm, FReg); } wait_all(); fence(all, FPlain);
    open(); dma(1, 0, P.K * 4, false);
    open(); activations(even, conv, ct, ctm);
    f17 = (ct + 1) / 2; f18 = ct / 2; return ct; }
  void build() { const uint32_t ct = prefix();
    const uint32_t n = uint32_t(L.size());                     // ring tokens so far: broadcasts on channel 2 (flag 17) and channel 32 (flag 18)
    for (uint32_t j = 0; j < n; ++j) { P = L[j]; open(); dma(2, 1 + j, P.weight_bytes(), false); if (!P.last) open(); weights_and_multiply(); f17 += P.passes() * P.cores * P.blocks; if (!P.last) { broadcast(16, P.obase, P.out_tile(), ct); f17 += 8; f18 += 8; settle(); } }
    open(); outputs(ct, 1 + n);
  }
protected:
  Gen() : prof(santafe_a0_packet_profile()) {}
  std::vector<Plan> L; Plan P; uint32_t f17 = 0, f18 = 0; int64_t wunits = 0;  // wunits: weight ring units of earlier layers
  const EdgeTpuPacketProfile &prof;
  void open() { chunks.emplace_back(); }
  void raw(const Bytes &b) { chunks.back().insert(chunks.back().end(), b.begin(), b.end()); }
  template <class D> void put(const D &d) { Bytes b; std::string e; need(encode_gemm_packet(prof, d, &b, nullptr, &e), e.c_str()); raw(b); }
  void delta(const TensorOpDesc &a, const TensorOpDesc &d) { Bytes b; std::string e; need(encode_tensor_op_delta(prof, a, d, &b, nullptr, &e), e.c_str()); raw(b); }
  // own table codec for the packets FreeTPU has no matching encoder for
  struct T { const g6::Schema *s; Bytes b; explicit T(uint32_t tag) : s(g6::schema(tag)), b(s->bytes, 0) { set("op", tag >> 6); }
    void set(const std::string &n, int64_t v) { for (auto &f : s->f) if (f.name == n) { need(f.s ? v >= -(int64_t(1) << (f.w - 1)) && v < (int64_t(1) << (f.w - 1)) : f.w >= 63 || uint64_t(v) >> f.w == 0, "field range"); g6::put(b.data(), f.at, f.w, uint64_t(v)); return; } need(false, n.c_str()); }
    void bits(size_t lo, uint32_t w, uint64_t v) { g6::put(b.data(), lo, w, v); } };

  // ---- synchronisation. Tile masks, engine mask, core mask and counts are fields; the rest are CONSTANTS copied from the compiled programs, meaning unknown
  void sync_reg(uint32_t tiles, uint32_t v157) { T t(0x680); t.set("tiles", tiles); t.set("seq", seq++); t.set("cores", 1); t.bits(104, 2, 3); t.bits(118, 1, 1); t.set("notify", 1); t.bits(157, 8, v157); raw(t.b); }
  void barrier(uint32_t tiles, uint32_t engines, bool notify) { T t(0x680); t.set("tiles", tiles); t.set("seq", seq++); t.bits(48, 16, 0xffff); t.set("engines", engines); t.set("cores", 0x3f); t.bits(103, 21, 0x1fffff); t.set("notify", notify); raw(t.b); }
  void wait_all() { T t(0x680); t.set("tiles", 0xffff); t.set("seq", seq++); t.set("cores", 0x3f); t.bits(104, 2, 3); t.bits(109, 4, 15); t.bits(118, 6, 0x3f); t.set("notify", 1); raw(t.b); }
  void sleep_sync() { T t(0x680); t.set("tiles", 0xffff); t.set("seq", seq++); t.set("cores", 0x3f); t.bits(103, 21, 0x1fffff); t.set("notify", 1); raw(t.b); }
  enum FK { FPlain, FReg, FStart, FEnd };
  void fence(uint32_t tiles, FK k) { T t(0x900); t.set("seq", seq++); t.set("tiles", tiles); t.bits(99, 1, 1); t.bits(124, 16, tiles);
    if (k == FReg) { t.bits(719, 1, 1); t.bits(735, 1, 1); } if (k == FStart) { t.bits(52, 22, 0x3fffff); t.bits(716, 8, 0xff); } if (k == FEnd) t.bits(716, 8, 0xec); raw(t.b); }
  void drain_fence(uint32_t count) { T t(0x900); t.set("seq", seq++); t.bits(269, 25, count); t.bits(699, 1, 1); t.bits(719, 1, 1); t.bits(724, 1, 1); raw(t.b); }
  void halt() { T t(0x900); t.set("seq", 0x40000); t.bits(32, 20, 0xfffff); t.bits(124, 20, 0xfffff); t.bits(716, 8, 0xff); t.bits(736, 1, 1); raw(t.b); }

  // ---- host DMA. The address field holds the slot number until the DIVE program writes the real address (bits [100:37])
  void dma(uint32_t kind, uint32_t slot, uint32_t bytes, bool out) { T t(0xa40); t.set("seq", seq++); t.set("kind", kind); t.set("dram", slot); t.set("stride0", out ? bytes : 1); t.set("affects", 1); t.set("c431", out ? 0 : 1); t.set("prod_bytes_m1", bytes - 1); t.set("cons_bytes_m1", bytes - 1); raw(t.b); }

  // Shared-memory ring: `grp` rows are one unit of synchronisation, `ring` units in the ring, `units` in all. Loops are merged when grp = 1.
  struct Ring { uint32_t grp, ring, units; };
  template <class F> static void ring_loops(const Ring &r, F &&loop) {  // loop(i, step, trip, affects)
    const uint32_t turns = (r.units + r.ring - 1) / r.ring; uint32_t i = 0; if (r.grp > 1) loop(i++, 1, r.grp - 1, true); loop(i++, r.grp, r.ring - 1, true); loop(i++, 0, turns - 1, false); }
  void pop(bool act, const Ring &r, int64_t before = 0) { T t(0x940); t.set("seq", seq++); t.set("is_act", act); const uint32_t u = r.grp > 1 ? 1 : 0; int64_t cov = 0; uint32_t aff = 0;
    int64_t step[5] = {}, trip[5] = {}; ring_loops(r, [&](uint32_t i, int64_t s, uint32_t n, bool a) { step[i] = s; trip[i] = n; aff |= uint32_t(a) << i; });
    for (uint32_t i = 0; i < 5; ++i) { t.set("sm.stride" + std::to_string(i), step[i] - cov); t.set("sm.trip" + std::to_string(i), trip[i]); if (aff >> i & 1) cov += step[i] * trip[i]; }
    t.set("sm.affects", aff); if (uint32_t rem = r.units % r.ring) { t.set("sm.last_trip", rem - 1); t.set("sm.last_loop", u + 1); t.set("sm.last_skip", r.ring - rem); }
    t.set("c232", aff); t.set("sync_flag", act ? 2 : 3); t.set("sync_mode", u); t.set("sync_target", 1 - int64_t(r.ring) + before); t.set("sync_present", 1); t.set("final", 1); raw(t.b); }
  void infeed(bool act, const Ring &r, uint32_t channel, uint32_t targets, uint32_t token_loop, int64_t before = 0) { RingInfeedDesc f; f.seq = seq++; f.kind = act ? InfeedKind::ACTIVATION : InfeedKind::PARAMETER; const uint32_t u = r.grp > 1 ? 1 : 0;
    ring_loops(r, [&](uint32_t i, int64_t s, uint32_t n, bool a) { f.shared_memory.loops[i] = {s, n, a}; });
    if (uint32_t rem = r.units % r.ring) { f.shared_memory.last_trip = rem - 1; f.shared_memory.last_loop = u + 1; f.shared_memory.last_skip = r.ring - rem; }
    f.shared_memory.tail_bytes_m1 = f.shared_memory.beat_bytes_m1 = 63; f.produce_a = {true, token_loop}; f.produce_b = {true, u}; f.watchers[0].flag = act ? 0 : 1; f.watchers[0].loop = u; f.watchers[0].target = int32_t(1 + before); f.watchers[0].increment = 1; f.watchers[0].enable = true; f.channel_mask = channel; f.target_mask = targets; put(f); }
  uint32_t slot0 = 1;
  void base_reg(uint32_t tiles, uint32_t reg, uint32_t cores, uint32_t v) { TileLoadStoreDesc s; s.tile_mask = tiles; s.seq = seq++; s.register_index = reg; s.data = v; s.core_mask = cores; put(s); }

  void activations(bool even, uint32_t conv, uint32_t ct, uint32_t ctm) {
    const uint32_t bytes = P.K * 4, take = conv * 4, tmp = 2 * P.K, last = P.K - (ct - 1) * conv;     // K x f32 from the host; the fp16 copy of this tile goes to `tmp`
    const Ring r{1, 14, bytes / 64}; pop(true, r); const uint32_t ich = even ? 2 : 0x20; infeed(true, r, ich, ctm, 2);
    for (uint32_t t = 0; t < ct; ++t) { const uint32_t n = t + 1 == ct ? last * 4 : take; RingReceiveDesc d; d.header.tile_mask = 1u << t; d.header.seq = seq++; const uint32_t beats = (n + 63) / 64; d.destination.loops[0] = {64, beats - 1, true};
      d.destination.tail_mask = n % 64 && beats > 1 ? 1 : 0; d.destination.tail_bytes_m1 = (n - 1) % 64; d.destination.beat_bytes_m1 = std::min(n, 64u) - 1; d.produce = {true, 0}; d.channel_mask = ich; d.filter_a = {1, 0}; d.filter_b = {t * take, 0, bytes - t * take - n}; d.core_mask = 1; put(d); }
    wait_all(); fence(0xffff, FPlain); barrier(0xffff, 0xf9, false);
    // f32 -> fp16: 0x240, up to 3 values per core
    auto cvt = [&](uint32_t tiles, uint32_t cores, uint32_t in, uint32_t out, uint32_t n, uint32_t regs) { TensorOpDesc o; o.opcode = TensorOpcode::PARTIAL_SUM_ADD; o.header.tile_mask = tiles; o.header.seq = seq++; o.header.base_register_enable = regs; o.activation.base = in; o.activation.loops[0] = {12, 0, true}; o.activation.tail_mask = 2; o.activation.tail_bytes_m1 = n * 4 - 1; o.activation.beat_bytes_m1 = 11;
      o.output.base = out; o.output.loops[0] = {n * 2, 0, true}; o.output.tail_bytes_m1 = o.output.beat_bytes_m1 = n * 2 - 1; o.accumulator.loops[0].step = 1; o.produce_output = {true, 1}; o.mode_2220 = 1; o.mode_2222 = true; o.core_mask = cores; o.activation_type = o.weight_type = OperandType::FP16; o.gemm_loop_depth = 1; o.active_cells_a_m1 = o.active_cells_b_m1 = n - 1; o.output_type = OutputType::FP16; o.scale_bits = 0x3f800000; o.clamp_max_bits = 0x7f800000; o.clamp_min_bits = 0xff800000; return o; };
    if (even) { const uint32_t it = conv / (4 * P.ccores); need(P.ccores >= 2 && P.ccores <= 6 && it * 4 * P.ccores == conv, "conversion cores"); for (uint32_t j = 0; j < P.ccores; ++j) { const uint32_t c = (j + 1) % P.ccores; base_reg(ctm, 0, 1u << c, c * it * 16); base_reg(ctm, 2, 1u << c, tmp + c * it * 8); }
      TensorOpDesc o = cvt(ctm, (1u << P.ccores) - 1, 0, 0, 4, 5); o.trips[1] = it - 1; o.activation.loops[0] = {16, it - 1, true}; o.activation.beat_bytes_m1 = 15; o.output.loops[1] = {8, it - 1, true}; o.accumulator.loops[1].trip = it - 1; o.accumulator.ring_loop = 1; o.accumulator.ring_size = 4; put(o); }
    else {
    const uint32_t full = ctm >> 1; need(last == 4, "last tile of the conversion: only 3 + 1 values built");
    TensorOpDesc a = cvt(ctm, 1, 0, tmp, 3, 0); put(a); for (uint32_t c : {2u, 3u, 4u, 5u, 1u}) { base_reg(full, 0, 1u << c, 12 * c); base_reg(full, 2, 1u << c, tmp + 6 * c); }
    TensorOpDesc b = cvt(full, 0x3e, 0, 0, 3, 5); delta(a, b); TensorOpDesc c = cvt(1u << (ct - 1), 2, 12, tmp + 6, 1, 0); delta(b, c); }
    barrier(0xffff, 0xf9, false); if (!even) { sync_reg(ctm, 33); fence(ctm, FReg); } sync_reg(0xffff, 49); fence(0xffff, FReg);
    broadcast(ct, tmp, conv * 2, ct, last * 2); settle();
  }
  void settle() { wait_all(); fence(0xffff, FPlain); barrier(0xffff, 0xf9, false); wait_all(); fence(0xffff, FPlain); }
  // tiles 0 .. nt-1 send `bytes` from `from` to address t x bytes of every tile, taking turns on two ring channels (even tiles: channel 2, flag 17; odd tiles: channel 32, flag 18). infeed: number of tiles that also counted the activation infeed on flag 17
  void broadcast(uint32_t nt, uint32_t from, uint32_t bytes, uint32_t infeed, uint32_t short_last = 0, uint32_t to = 0) { const bool first = f17 == 0 && f18 == 0;
    for (uint32_t t = 0; t < nt; ++t) { const bool odd = t & 1; const uint32_t n = t + 1 == nt && short_last ? short_last : bytes; RingTransmitDesc x; x.header.tile_mask = 1u << t; x.header.seq = seq++; x.source.base = from; const uint32_t beats = (n + 63) / 64; need(beats == 1 || n % 64 == 0, "broadcast beats"); x.source.loops[0] = {64, beats - 1, true}; x.source.tail_bytes_m1 = x.source.beat_bytes_m1 = std::min(n, 64u) - 1; x.produce_a = {true, 0}; x.produce_b = {true, 1};
      need(odd || t < infeed, "even tile without activation infeed"); (void)first; x.watchers[0].flag = odd ? 18 : 17; x.watchers[0].target = int32_t(t / 2 + (odd ? f18 : f17 + 1)); x.watchers[0].enable = true; x.channel_mask = odd ? 0x20 : 2; x.target_mask = 0xffff; put(x);
      RingReceiveDesc d; d.tag = odd ? 0x480 : 0x440; d.header.tile_mask = 0xffff; d.header.seq = seq++; d.destination.base = to + t * bytes; d.destination.loops[0] = {64, beats - 1, true}; d.destination.tail_bytes_m1 = d.destination.beat_bytes_m1 = std::min(n, 64u) - 1; d.produce = {true, 0}; d.channel_mask = odd ? 0x20 : 2; d.filter_a = {1, 0}; d.core_mask = 1; put(d); } }

  void weights_and_multiply() {
    const uint32_t ch = P.chunk(), beat = P.rowbeat ? P.cells * P.bits / 4 : P.cells * 4, turns = P.passes() * P.cores * P.blocks; const Ring r{ch / 64, 16, turns * 16}; pop(false, r, wunits); infeed(false, r, 2, 0xffff, r.grp > 1 ? 2 : 1, wunits); wunits += r.units;
    for (uint32_t t = 0; t < 16; ++t) {
      RingReceiveDesc d; d.header.tile_mask = 1u << t; d.header.seq = seq++; d.destination.base = P.wbase; d.destination.loops[0] = {64, ch / 64 - 1, true}; d.destination.loops[1] = {ch, P.cores - 1, true}; d.destination.loops[2] = {0, P.passes() * P.blocks - 1, false}; d.destination.ring_loop = 2; d.destination.ring_size = ch * P.cores; d.destination.tail_bytes_m1 = d.destination.beat_bytes_m1 = 63; d.produce = {true, 2};
      for (uint32_t c = 0; c < P.cores; ++c) { auto &w = d.watchers[c]; w.flag = 13; w.loop = 2; w.target = -1; w.increment = 1; w.enable = true; w.sub_flag = c; w.destination = true; }
      d.channel_mask = 2; d.filter_a = {7, 1}; d.filter_b = {t * ch, 15 * ch, (15 - t) * ch}; d.core_mask = 1; put(d);
      for (uint32_t j = 0; j < P.nreg(); ++j) { const uint32_t c = (j + 1) % P.nreg(); base_reg(1u << t, 0, 1u << c, P.wbase + (c < P.cores ? c * ch : 0)); }
      NarrowToWideDesc n; n.header.tile_mask = 1u << t; n.header.seq = seq++; n.header.base_register_enable = 1; n.source.loops[0] = {beat, ch / beat - 1, true}; n.source.loops[1] = {0, P.passes() * P.blocks - 1, false}; n.source.ring_loop = 1; n.source.ring_size = ch * P.cores; n.source.tail_bytes_m1 = n.source.beat_bytes_m1 = beat - 1;
      n.destination.loops[0] = {1, P.rows - 1, true}; n.destination.loops[1] = {0, P.passes() - 1, false}; n.destination.loops[2].trip = P.blocks - 1; n.destination.ring_loop = 1; n.destination.ring_size = P.rows; n.destination.tail_bytes_m1 = n.destination.beat_bytes_m1 = P.cells * 4 - 1; n.produce = {true, 1};
      n.watchers[0].flag = 14; n.watchers[0].loop = 1; n.watchers[0].target = 1; n.watchers[0].increment = 1; n.watchers[0].enable = true;
      auto &w = n.watchers[1]; w.flag = 1; w.unknown_flag = true; w.loop = 1; w.target = -1; w.increment = 1; w.enable = true; w.destination = true;
      n.cell_stride = {1, P.cells * 4 - 1, P.cells * 4 - 1, P.cells - 1, 1, 0, 0};
      n.conversion = 1; n.zero_point = P.zero(); n.source_bits_log2 = P.bits == 4 ? 2 : P.bits == 2 ? 1 : 0;                 // THE WEIGHT FORMAT: integer -> bf16, zero point, width code
      n.core_mask = (1u << P.cores) - 1; put(n);
      if (t == 0) { for (uint32_t j = 0; j < P.nreg(); ++j) { const uint32_t c = (j + 1) % P.nreg(); base_reg(0xffff, 2, 1u << c, P.obase + (c < P.cores ? c : 0) * P.cells * (P.last && !P.group ? 4 : 2) * (P.group ? 1 : P.blocks)); } multiply(); }
    }
    wait_all(); fence(0xffff, FPlain); barrier(0xffff, 0xf9, false);
  }
  // Outer loop (loop 2): either `blocks` output blocks over the same inputs (compiled reference q8192x512_i2), or one partial sum per 128 inputs (group; same loop, the inputs move on: address flag of loop 2 as in the compiled 128-row program)
  void multiply() { TensorOpDesc o; const uint32_t outer = P.group ? P.K / 128 : P.blocks, inner = P.group ? 128 / (2 * P.rows) : P.passes(), pt = inner - 1, es = P.last && !P.group ? 4 : 2, ob = P.cells * es; o.opcode = TensorOpcode::MAC; o.header.tile_mask = 0xffff; o.header.seq = seq++; o.header.base_register_enable = kOutputBaseRegisterEnable; o.trips[0] = P.rows - 1; o.trips[1] = pt; o.trips[2] = outer - 1;
    o.activation.base = P.act; o.activation.loops[0] = {4, P.rows - 1, true}; o.activation.loops[1] = {P.rows * 4, pt, true}; o.activation.loops[2] = {P.group ? 256 : 0, outer - 1, P.group}; o.activation.tail_bytes_m1 = o.activation.beat_bytes_m1 = 3;
    o.output.loops[0] = {ob, 0, true}; if (outer > 1) o.output.loops[1] = {P.group ? P.cores * P.cells * 2 : ob, outer - 1, true}; o.output.tail_bytes_m1 = o.output.beat_bytes_m1 = ob - 1;
    o.weight.loops[0] = {4, P.rows - 1, true}; o.weight.loops[1] = {0, pt, false}; o.weight.loops[2].trip = outer - 1; o.weight.ring_loop = 1; o.weight.ring_size = P.rows * 4; o.accumulator.base = 8 * P.rows; o.accumulator.loops[0] = {0, P.rows - 1, false}; o.accumulator.loops[1] = {4, 0, true}; o.accumulator.loops[2] = {0, pt, false}; if (outer > 1) { o.accumulator.loops[3].trip = outer - 1; o.accumulator.ring_loop = 3; o.accumulator.ring_size = 4; }
    o.produce_output = {true, 1}; o.produce_weight = {true, 1}; o.produce_accumulator = {true, 2}; auto &w = o.watchers[0]; w.flag = 13; w.unknown_flag = true; w.loop = 1; w.target = 1; w.increment = 1; w.enable = true;
    o.mode_2219 = true; o.mode_2220 = 1; o.mode_2222 = true; o.core_mask = (1u << P.cores) - 1; o.activation_type = OperandType::FP16; o.weight_type = OperandType::BF16; o.gemm_loop_depth = 2; o.reduction_loop_mask = 3; o.active_cells_a_m1 = o.active_cells_b_m1 = P.cells - 1; o.output_type = es == 4 ? OutputType::FP32 : OutputType::FP16; std::memcpy(&o.scale_bits, &P.scale, 4); o.clamp_max_bits = 0x7f800000; o.clamp_min_bits = 0xff800000; put(o); }

  // Sum over G values times G fp16 scales for every channel: one 0x200 packet per program part, compiled references dw16 (16 x 512) and dw4 (4 x 2,048). Core 0 works through ch / 8 blocks of 8 channels. Scales come from the ring straight into wide memory: 64 B = 8 channels x 2 values + 32 B unused.
  void dot(uint32_t from, uint32_t to, uint32_t ch, uint32_t G, bool fp32, bool table) { need(G % 2 == 0 && G >= 2 && G <= 16 && ch % 8 == 0, "scale stage shape"); const uint32_t R = G / 2, nb = ch / 8; const Ring r{1, 14, nb * R * 16}; pop(false, r, wunits); infeed(false, r, 2, 0xffff, 2, wunits); wunits += r.units;
    for (uint32_t t = 0; t < 16; ++t) { RingReceiveDesc d; d.header.tile_mask = 1u << t; d.header.seq = seq++; d.destination.loops[0] = {1, 0, false}; d.destination.loops[1] = {1, R - 1, true}; d.destination.loops[2] = {0, nb - 1, false}; d.destination.ring_loop = 2; d.destination.ring_size = R; d.destination.tail_mask = 1; d.destination.tail_bytes_m1 = d.destination.beat_bytes_m1 = 63; d.produce = {true, 2}; auto &w = d.watchers[0]; w.flag = 1; w.unknown_flag = dot_unk; w.loop = 2; w.target = -1; w.increment = 1; w.enable = true; w.destination = true;
      d.channel_mask = 2; d.to_wide_memory = true; d.filter_a = {7, 1}; d.filter_b = {64 * t, 960, 960 - 64 * t}; d.core_mask = 1; put(d);
      if (t == 0) { if (table) silu_table(1); TensorOpDesc o; o.opcode = TensorOpcode::HIGH_BANDWIDTH_MAC; o.header.tile_mask = 0xffff; o.header.seq = seq++; o.trips[0] = G - 1; o.trips[1] = nb - 1; o.activation.base = from; o.activation.loops[0] = {ch * 2, G - 1, true}; o.activation.loops[1] = {16, nb - 1, true}; o.activation.tail_mask = 2; o.activation.tail_bytes_m1 = o.activation.beat_bytes_m1 = 15; const uint32_t ob = fp32 ? 32 : 16; o.output.base = to; o.output.loops[0] = {ob, 0, true}; o.output.loops[1] = {ob, nb - 1, true}; o.output.tail_bytes_m1 = o.output.beat_bytes_m1 = ob - 1;
        o.weight.loops[0] = {2, G - 1, true}; o.weight.loops[1] = {0, nb - 1, false}; o.weight.ring_loop = 1; o.weight.ring_size = 2 * G; o.accumulator.base = 4 * G; o.accumulator.loops[0].trip = G - 1; o.accumulator.loops[2].trip = nb - 1; o.accumulator.ring_loop = 2; o.accumulator.ring_size = 4; o.produce_output = {true, 1}; o.produce_weight = {true, 1}; o.produce_accumulator = {true, 2}; auto &q = o.watchers[0]; q.flag = 14; q.loop = 1; q.target = 1; q.increment = 1; q.enable = true;
        o.mode_2220 = 1; o.mode_2222 = true; o.core_mask = 1; o.activation_type = o.weight_type = OperandType::FP16; o.element_mode = 4; o.gemm_loop_depth = 1; o.reduction_loop_mask = 1; o.active_cells_a_m1 = o.active_cells_b_m1 = 7; o.output_type = fp32 ? OutputType::FP32 : OutputType::FP16; o.scale_bits = 0x3f800000; o.clamp_max_bits = 0x7f800000; o.clamp_min_bits = 0xff800000; if (table) { o.mode_2367 = 1; o.clamp_min_bits = 0xc139999a; } put(o); } }
    wait_all(); fence(0xffff, FPlain); barrier(0xffff, 0xf9, false); }
  bool dot_unk = false;
  // silu as 8 polynomial pieces of degree 4, applied by the hardware to the output of the next multiply that asks for it (0x040 / 0x200 field 2367 = 1, lower clamp -11.6). Numbers read from the compiled expert (they are fitted constants, not code)
  // out = a x b, 8 values per core, one 0x100 packet (compiled reference expert_pt chunk 7). Always written as a full packet (the compiler writes it as a delta)
  void product(uint32_t a, uint32_t b, uint32_t to, uint32_t cores) { for (uint32_t j = 0; j < cores; ++j) { const uint32_t c = (j + 1) % cores; base_reg(0xffff, 0, 1u << c, a + 16 * c); base_reg(0xffff, 2, 1u << c, to + 16 * c); base_reg(0xffff, 1, 1u << c, b + 16 * c); }
    TensorOpDesc o; o.opcode = TensorOpcode::PARALLEL_DOT_PRODUCT; o.header.tile_mask = 0xffff; o.header.seq = seq++; o.header.base_register_enable = 7; o.activation.loops[0] = {16, 0, true}; o.activation.tail_mask = 2; o.activation.tail_bytes_m1 = o.activation.beat_bytes_m1 = 15; o.output.loops[0] = {16, 0, true}; o.output.tail_bytes_m1 = o.output.beat_bytes_m1 = 15; o.weight.loops[0] = {16, 0, true}; o.accumulator.loops[0].step = 1; o.produce_output = {true, 1}; o.mode_2220 = 1; o.mode_2222 = true; o.core_mask = (1u << cores) - 1; o.activation_type = o.weight_type = OperandType::FP16; o.element_mode = 4; o.gemm_loop_depth = 1; o.active_cells_a_m1 = o.active_cells_b_m1 = 7; o.output_type = OutputType::FP16; o.scale_bits = 0x3f800000; o.clamp_max_bits = 0x7f800000; o.clamp_min_bits = 0xff800000; put(o); barrier(0xffff, 0xf9, false); }
  void silu_table(uint32_t cores) { static const uint32_t C[47] = {0xbebd738c, 0xbe0f68fd, 0xbca466e8, 0xbaa88b11, 0xb802061e, 0xbf27fd61, 0xbe88f68f, 0xbd179715, 0xbacdec1d, 0x37bd8cce, 0x3c93ef9e, 0x3f12a84f, 0x3eba40b2, 0x3dae4aca, 0x3beb7920, 0x38700000, 0x3f00020e, 0x3e7ee70b, 0xb912ea6a, 0xbc9224a5, 0x3c8a04ee, 0x3edbf571, 0x3eb94e7e, 0xbdad15b0, 0x3be93b70, 0xbf31221b, 0x3fa65a75, 0xbd4352af, 0x3b4cc75d, 0xb87fa7d7, 0xbe99ede5, 0x3f8dedba, 0xbc739799, 0x3a6d867f, 0xb7adef8d, 0x00000000, 0x3f800000, 0x00000000, 0x00000000, 0x00000000, 0xc0c623aa, 0xc0474962, 0xbf377594, 0x3f82d1a1, 0x404db60a, 0x40d1b9ad, 0x4144cccd}; T t(0x640); t.set("tiles", 0xffff); t.set("seq", seq++); for (int i = 0; i < 40; ++i) t.bits(76 + 32 * size_t(i), 32, C[i]); for (int i = 0; i < 7; ++i) t.bits(1356 + 32 * size_t(i), 32, C[40 + i]); t.set("degree", 4); t.set("cores", cores); raw(t.b); }

  void outputs(uint32_t ct, uint32_t slot) {
    const uint32_t n = P.out_tile(), beats = n / 64, tokens = f17;    // ring tokens (flag 17) so far: broadcasts on channel 2 + turns of the weight infeeds; + 1 activation infeed on the conversion tiles
    for (uint32_t t = 0; t < 16; ++t) { RingTransmitDesc x; x.header.tile_mask = 1u << t; x.header.seq = seq++; x.source.base = P.obase; x.source.loops[0] = {64, beats - 1, true}; x.source.tail_bytes_m1 = x.source.beat_bytes_m1 = 63; x.produce_a = {true, 0}; x.produce_b = {true, 1};
      x.watchers[0].flag = 17; x.watchers[0].target = int32_t(tokens + (t < ct ? 1 : 0) + t); x.watchers[0].enable = true; x.channel_mask = 1; x.target_mask = kRingSharedMemoryTarget; put(x);
      dma(3, slot + t, n, true); RingOutfeedDesc f; f.seq = seq++; f.bytes = n; f.channel_mask = 1; Bytes b; std::string e; need(encode_ring_outfeed(prof, f, &b, nullptr, &e), e.c_str()); g6::put(b.data(), 301, 3, 0);  /* FreeTPU sets the loop of the short last beat; the compiler leaves it 0 when the last beat is full (layer_i4_v20 chunk 17) */ raw(b); drain_fence(2 * t + 1); }
    wait_all(); fence(0xffff, FPlain); sync_reg(0xffff, 32); fence(0xffff, FReg); sleep_sync(); fence(0xffff, FEnd); halt();
  }
};
}  // namespace gen
