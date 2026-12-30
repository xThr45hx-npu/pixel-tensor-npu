// Building blocks for simple steps on the matrix part of the G6, written while a model loads. One pass = 32,768 values of each input, f32 in and out, order kept.
// Every tile takes only its own 2,048 values (8 KB) of an input, turns them into f16, computes, and writes f32 back. Packet builders: kernels/expert/gen.hpp, FreeTPU encoders (Apache-2.0).
#pragma once
#include "gen.hpp"
namespace jit {
using namespace gen;
enum : uint32_t { VALS = 32768, PER = 2048, F32 = 0 /* 8 KB landing place */, SLOT0 = 8192 /* f16 slots of 4 KB */, OUT = 8192 + 8 * 4096 /* 8 KB f32 */, TOP = OUT + 8192 };
constexpr uint32_t slot(uint32_t i) { return SLOT0 + i * 4096; }
struct Elem : Gen {
  Elem() { P.K = VALS; P.N = 1024; P.bits = 4; P.cores = 4; P.cells = 16; P.rows = 16; P.ccores = 4; P.wbase = 0; P.obase = OUT; P.act = 0; P.last = false; P.blocks = 1; P.scale = 1.f; L = {P}; }
  using Gen::chunks; using Gen::silu_table;
  struct Place { uint32_t chunk, off, input /* 0, 1, .. ; 255 = output */, bytes; }; std::vector<Place> places;   // where an address has to go in: packet at chunks[chunk] + off, memory = that input (or the output) + bytes
  uint32_t inputs = 0;
  void start() { open(); sync_reg(0xffff, 33); fence(0xffff, FReg); barrier(0xffff, 0xff, true); fence(0xffff, FStart); open(); barrier(0xffff, 0xf9, false); wait_all(); fence(0xffff, FPlain); }
  void sync() { wait_all(); fence(0xffff, FPlain); barrier(0xffff, 0xf9, false); }
  // chunk pair: DMA of one input (its address is filled in by the control core), then every tile keeps its slice and converts it to f16 in slot s
  void load(uint32_t dram, uint32_t s) {
    open(); places.push_back({uint32_t(chunks.size() - 1), 0, inputs++, 0}); dma(2, dram, VALS * 4, false); open(); const Ring r{1, 14, VALS * 4 / 64}; pop(false, r, wunits); infeed(false, r, 2, 0xffff, 2, wunits); wunits += r.units;
    for (uint32_t t = 0; t < 16; ++t) { RingReceiveDesc d; d.header.tile_mask = 1u << t; d.header.seq = seq++; d.destination.base = F32; d.destination.loops[0] = {64, PER * 4 / 64 - 1, true}; d.destination.tail_bytes_m1 = d.destination.beat_bytes_m1 = 63; d.produce = {true, 0}; d.channel_mask = 2; d.filter_a = {1, 0}; d.filter_b = {t * PER * 4, 0, (15 - t) * PER * 4}; d.core_mask = 1; put(d); }
    ++f17; sync(); half(slot(s)); }
  void half(uint32_t to) {                                                                // f32 -> f16, 4 cores x 4 values x 128
    for (uint32_t c = 0; c < 4; ++c) { base_reg(0xffff, 0, 1u << c, F32 + c * 2048); base_reg(0xffff, 2, 1u << c, to + c * 1024); }
    TensorOpDesc o; o.opcode = TensorOpcode::PARTIAL_SUM_ADD; o.header.tile_mask = 0xffff; o.header.seq = seq++; o.header.base_register_enable = 5; o.trips[1] = 127; o.activation.loops[0] = {16, 127, true}; o.activation.tail_mask = 2; o.activation.tail_bytes_m1 = 15; o.activation.beat_bytes_m1 = 15;
    o.output.loops[0] = {8, 0, true}; o.output.loops[1] = {8, 127, true}; o.output.tail_bytes_m1 = o.output.beat_bytes_m1 = 7; o.accumulator.loops[0].step = 1; o.accumulator.loops[1].trip = 127; o.accumulator.ring_loop = 1; o.accumulator.ring_size = 4; o.produce_output = {true, 1}; o.mode_2220 = 1; o.mode_2222 = true; o.core_mask = 0xf;
    o.activation_type = o.weight_type = OperandType::FP16; o.gemm_loop_depth = 1; o.active_cells_a_m1 = o.active_cells_b_m1 = 3; o.output_type = OutputType::FP16; o.scale_bits = 0x3f800000; o.clamp_max_bits = 0x7f800000; o.clamp_min_bits = 0xff800000; put(o); barrier(0xffff, 0xf9, false); }
  // y = a * b over the 2,048 values of a tile, 4 cores x 8 values x 64; f32 = result into the output place; curve: apply the loaded table to the product, input limited to lo ..
  void mul(uint32_t a, uint32_t b, uint32_t to, bool f32, bool curve, uint32_t lo) { const uint32_t es = f32 ? 4 : 2;
    for (uint32_t c = 0; c < 4; ++c) { base_reg(0xffff, 0, 1u << c, a + c * 16); base_reg(0xffff, 1, 1u << c, b + c * 16); base_reg(0xffff, 2, 1u << c, to + c * 8 * es); }
    TensorOpDesc o; o.opcode = TensorOpcode::PARALLEL_DOT_PRODUCT; o.header.tile_mask = 0xffff; o.header.seq = seq++; o.header.base_register_enable = 7; o.trips[1] = 63; o.activation.loops[0] = {16, 0, true}; o.activation.loops[1] = {64, 63, true}; o.activation.tail_mask = 2; o.activation.tail_bytes_m1 = o.activation.beat_bytes_m1 = 15;
    o.weight.loops[0] = {16, 0, true}; o.weight.loops[1] = {64, 63, true}; o.output.loops[0] = {int32_t(8 * es), 0, true}; o.output.loops[1] = {int32_t(32 * es), 63, true}; o.output.tail_bytes_m1 = o.output.beat_bytes_m1 = 8 * es - 1; o.accumulator.loops[0].step = 1; o.accumulator.loops[1].trip = 63; o.accumulator.ring_loop = 1; o.accumulator.ring_size = 4;
    o.produce_output = {true, 1}; o.mode_2220 = 1; o.mode_2222 = true; o.core_mask = 0xf; o.activation_type = o.weight_type = OperandType::FP16; o.element_mode = 4; o.gemm_loop_depth = 1; o.active_cells_a_m1 = o.active_cells_b_m1 = 7; o.output_type = f32 ? OutputType::FP32 : OutputType::FP16; o.scale_bits = 0x3f800000; o.clamp_max_bits = 0x7f800000; o.clamp_min_bits = curve ? lo : 0xff800000; if (curve) o.mode_2367 = 1; put(o); barrier(0xffff, 0xf9, false); }
  void store(uint32_t dram) {                                                             // last chunk: 16 tiles x 8 KB back to memory; address = pass + tile x 8 KB, one DMA packet per tile
    wait_all(); fence(0xffff, FPlain); barrier(0xffff, 0xff, true); fence(0xffff, FStart); barrier(0xffff, 0xf9, false); open();
    for (uint32_t t = 0; t < 16; ++t) { RingTransmitDesc x; x.header.tile_mask = 1u << t; x.header.seq = seq++; x.source.base = OUT; x.source.loops[0] = {64, 127, true}; x.source.tail_bytes_m1 = x.source.beat_bytes_m1 = 63; x.produce_a = {true, 0}; x.produce_b = {true, 1}; x.watchers[0].flag = 17; x.watchers[0].target = int32_t(t); x.watchers[0].enable = true; x.channel_mask = 1; x.target_mask = kRingSharedMemoryTarget; put(x);
      places.push_back({uint32_t(chunks.size() - 1), uint32_t(chunks.back().size()), 255, t * PER * 4}); dma(3, dram + t, PER * 4, true); RingOutfeedDesc f; f.seq = seq++; f.bytes = PER * 4; f.channel_mask = 1; Bytes b; std::string e; need(encode_ring_outfeed(prof, f, &b, nullptr, &e), e.c_str()); g6::put(b.data(), 301, 3, 0); raw(b); drain_fence(2 * t + 1); }
    wait_all(); fence(0xffff, FPlain); sync_reg(0xffff, 32); fence(0xffff, FReg); sleep_sync(); fence(0xffff, FEnd); halt(); }
};
}  // namespace jit
