// JIT blocks for attention over a long cache. Heads lie side by side ("lanes"): a row = [rep][8] values, the 8 lanes of a core are 8 cached heads, core c takes repetition c. So a sum over the head size (scores) or over the cached words (mix) is finished in its lane.
// The cache comes in fp16, [words][head size][8 lanes], and goes straight into the tiles' memory, q and p come as f32. Two ways to share the work:
//   rows:   16 words of the text at once, one per tile; every tile gets the same piece of the cache
//   spread: a few words of the text, every tile has all of them and its own 16th of the cache (for writing word by word)
#pragma once
#include "rows.hpp"
namespace jit {
struct Att : Rows {
  enum : uint32_t { SMALL = 32768 /* q or p, 8,192 x fp16 */, AOUT = 49152 /* 32 KB */, BIG = 81920 /* the piece of the cache */, BIG_MAX = 524288, PIECE = 8192 };
  static constexpr uint32_t SPREAD = 28672;                         // most C x Z for the spread blocks: one transfer
  uint32_t C, Z, rep, L, sent = 0;                                 // C: cached words per tile, Z: head size, L: lanes of a row
  Att(uint32_t c, uint32_t z, uint32_t r) : C(c), Z(z), rep(r), L(8 * r) { need(C >= 2 && C * L <= 8192 && Z * L <= 8192 && Z % 8 == 0 && rep >= 1 && rep <= 4 && big() <= BIG_MAX && big() >= 128, "attention: this size does not fit into one block"); }
  uint32_t big() const { return C * Z * 16; } uint32_t top() const { return BIG + big(); }
  void get(uint32_t in, uint32_t at, uint32_t b, bool same, uint32_t to) {   // b bytes per tile from byte `at` of input `in` on: the same for all, or tile after tile
    const uint32_t all = same ? b : 16 * b; need(b % 64 == 0 && all / 64 <= 14 * 8192, "attention: one transfer holds whole lines of 64 bytes, at most 7 MB"); open(); places.push_back({uint32_t(chunks.size() - 1), 0, in, at}); dma(2, 1 + in, all, false); open(); const Ring r{1, 14, all / 64}; pop(false, r, wunits); infeed(false, r, 2, 0xffff, 2, wunits); wunits += r.units;
    for (uint32_t t = 0; t < (same ? 1u : 16u); ++t) { RingReceiveDesc d; d.header.tile_mask = same ? 0xffffu : 1u << t; d.header.seq = seq++; d.destination.base = to; d.destination.loops[0] = {64, b / 64 - 1, true}; d.destination.tail_bytes_m1 = d.destination.beat_bytes_m1 = 63; d.produce = {true, 0}; d.channel_mask = 2; d.filter_a = {1, 0}; if (!same) d.filter_b = {t * b, 0, (15 - t) * b}; d.core_mask = 1; put(d); }
    ++f17; sync(); }
  void half(uint32_t n, uint32_t to) {                             // the n f32 values that just landed -> fp16
    const uint32_t tr = n / 16; for (uint32_t c = 0; c < 4; ++c) { base_reg(0xffff, 0, 1u << c, LAND + c * tr * 16); base_reg(0xffff, 2, 1u << c, to + c * tr * 8); }
    TensorOpDesc o; o.opcode = TensorOpcode::PARTIAL_SUM_ADD; o.header.tile_mask = 0xffff; o.header.seq = seq++; o.header.base_register_enable = 5; o.trips[1] = tr - 1; o.activation.loops[0] = {16, tr - 1, true}; o.activation.tail_mask = 2; o.activation.tail_bytes_m1 = o.activation.beat_bytes_m1 = 15; o.output.loops[0] = {8, 0, true}; o.output.loops[1] = {8, tr - 1, tr > 1}; o.output.tail_bytes_m1 = o.output.beat_bytes_m1 = 7;
    o.accumulator.loops[0].step = 1; o.accumulator.loops[1].trip = tr - 1; if (tr > 1) { o.accumulator.ring_loop = 1; o.accumulator.ring_size = 4; } base(o, 4, false, 0); this->put(o); barrier(0xffff, 0xf9, false); }
  void begin_send() { wait_all(); fence(0xffff, FPlain); barrier(0xffff, 0xff, true); fence(0xffff, FStart); barrier(0xffff, 0xf9, false); }
  void send(uint32_t from, uint32_t b, uint32_t to) {              // b bytes of every tile -> byte `to` of the output, tile after tile
    for (uint32_t p = 0; p < b; p += PIECE) { const uint32_t n = std::min(b - p, uint32_t(PIECE)); open(); for (uint32_t t = 0; t < 16; ++t, ++sent) { RingTransmitDesc x; x.header.tile_mask = 1u << t; x.header.seq = seq++; x.source.base = from + p; x.source.loops[0] = {64, n / 64 - 1, true}; x.source.tail_bytes_m1 = x.source.beat_bytes_m1 = 63; x.produce_a = {true, 0}; x.produce_b = {true, 1}; x.watchers[0].flag = 17; x.watchers[0].target = int32_t(sent); x.watchers[0].enable = true; x.channel_mask = 1; x.target_mask = kRingSharedMemoryTarget; this->put(x);
        places.push_back({uint32_t(chunks.size() - 1), uint32_t(chunks.back().size()), 255, to + t * b + p}); dma(3, 20 + t, n, true); RingOutfeedDesc f; f.seq = seq++; f.bytes = n; f.channel_mask = 1; Bytes y; std::string e; need(encode_ring_outfeed(prof, f, &y, nullptr, &e), e.c_str()); g6::put(y.data(), 301, 3, 0); raw(y); drain_fence(2 * sent + 1); } } }
  void end_send() { wait_all(); fence(0xffff, FPlain); sync_reg(0xffff, 32); fence(0xffff, FReg); sleep_sync(); fence(0xffff, FEnd); halt(); }
  void score(uint32_t q, uint32_t to, float scale) { op({q, int32_t(L * 2), 0, BIG, 16, int32_t(Z * 16), true, to, L * 4, Z, C, rep, true, 0, scale}); }
  void mixed(uint32_t p, uint32_t to, float scale) { op({p, int32_t(L * 2), 0, BIG, int32_t(Z * 16), 16, true, to, L * 4, C, Z, rep, true, 0, scale}); }
  // [0: q [16][Z][L], 1: k [C][Z][8]] -> [16][C][L] = q k x scale
  void scores_rows(float scale) { start(); get(0, 0, Z * L * 4, false, LAND); half(Z * L, SMALL); get(1, 0, big(), true, BIG); score(SMALL, AOUT, scale); begin_send(); send(AOUT, C * L * 4, 0); end_send(); }
  // [0: p [16][C][L], 1: v [C][Z][8]] -> [16][Z][L] = sum over the C words of p v x scale
  void mix_rows(float scale) { start(); get(0, 0, C * L * 4, false, LAND); half(C * L, SMALL); get(1, 0, big(), true, BIG); mixed(SMALL, AOUT, scale); begin_send(); send(AOUT, Z * L * 4, 0); end_send(); }
  void few(uint32_t W) const { need(W >= 1 && W * C * L <= 8192 && W * Z * L <= 8192, "attention: too many words for one block"); }
  // [0: q [W][Z][L], 1: k [16 C][Z][8]] -> [W][16 C][L]
  void scores_spread(uint32_t W, float scale) { few(W); start(); get(0, 0, W * Z * L * 4, true, LAND); half(W * Z * L, SMALL); get(1, 0, big(), false, BIG); for (uint32_t w = 0; w < W; ++w) score(SMALL + w * Z * L * 2, AOUT + w * C * L * 4, scale); begin_send(); for (uint32_t w = 0; w < W; ++w) send(AOUT + w * C * L * 4, C * L * 4, w * 16 * C * L * 4); end_send(); }
  // [0: p [W][16 C][L], 1: v [16 C][Z][8]] -> [W][16 parts][Z][L]: add up the parts
  void mix_spread(uint32_t W, float scale) { few(W); start(); for (uint32_t w = 0; w < W; ++w) { get(0, w * 16 * C * L * 4, C * L * 4, false, LAND); half(C * L, SMALL + w * C * L * 2); } get(1, 0, big(), false, BIG); for (uint32_t w = 0; w < W; ++w) mixed(SMALL + w * C * L * 2, AOUT + w * Z * L * 4, scale); begin_send(); for (uint32_t w = 0; w < W; ++w) send(AOUT + w * Z * L * 4, Z * L * 4, w * 16 * Z * L * 4); end_send(); }
};
}  // namespace jit
