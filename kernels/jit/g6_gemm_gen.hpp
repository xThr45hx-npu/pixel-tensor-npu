// SPDX-License-Identifier: Apache-2.0
// g6_gemm_gen.hpp — General M x K x N (4-bit / 2-bit) Tensor G6 FreeTPU matrix block generator.
// Reuses Tensor_G6_runtime/kernels/expert/gen.hpp (no Google compiler).
// Emits:
//   - Chunks 0..3 : Gen::prefix() (f32 [M, K_pad] -> fp16 resident at NA_X = 0 on all 16 tiles)
//   - Per slice s : w_dma (slot = w_slot0 + s) + gemm_mrow + scale_recv + fp16*fp16->fp32 + out_dma (16 tiles -> row-major [M, N_pad])
//   - Final chunk : epilog (sync_reg, sleep_sync, halt)
// Also records every 0xa40 DMA byte offset inside its chunk so any RV64 loop / runtime can patch host VAs in place.
#pragma once

#include <cstdlib>
#include "g6_gemm_plan.h"
#include "gen.hpp"
#include <cstring>
#include <vector>

namespace g6 {

struct DmaPatch {
  uint32_t chunk_idx;   // index into Gen::chunks
  uint32_t byte_off;    // byte offset of the 0xa40 packet inside chunks[chunk_idx]
  uint32_t kind;        // 1=act_in, 2=wgt_slice, 3=out_tile
  uint32_t slice_idx;   // slice index (0 for act_in)
  uint32_t tile_idx;    // tile 0..15 for kind==3, else 0
  uint32_t host_off;    // byte offset from input_va (kind=1), p1_va (kind=2), or output_va (kind=3)
  uint32_t bytes;       // transfer size per beat / total
};

// The raw sums of activations x whole-number weights go through fp16 (largest value 65,504). Models have single activations in the thousands (Qwen3's first word), so the sums are kept 64 times smaller there and made large again with the row scales, in f32.
constexpr float HEADROOM = 64.0f;
class GemmMrowGen : public gen::Gen {
public:
  g6_gemm_plan_t gp{};
  std::vector<DmaPatch> patches;

  explicit GemmMrowGen(const g6_gemm_plan_t &plan) : gp(plan) {
    gen::need(gp.nslices >= 1 && gp.na_top <= G6_GEMM_NARROW_MAX, "invalid g6_gemm_plan_t");
    // Configure base Gen::P for prefix() (f32 [act_floats] -> fp16 at NA_X = 0)
    P.K = gp.act_floats;
    P.N = 1024;
    P.bits = gp.bits;
    P.cores = 4;
    P.cells = 16;
    P.rows = G6_GEMM_ROWS;
    P.ccores = 4;
    P.wbase = gp.na_w_ring;
    P.obase = gp.na_raw;
    P.act = gp.na_x;
    P.last = false;
    P.blocks = 1;
    P.scale = 1.0f;
    L = {P};
  }

  void build_all() {
    // Chunks 0..3: prolog + act DMA (slot 0) + f32->fp16 broadcast into NA_X = 0
    prefix();
    patches.push_back({2u, 0u, 1u, 0u, 0u, 0u, gp.act_in_bytes});

    const uint32_t host_row_bytes = gp.N_pad * 4u;

    for (uint32_t si = 0; si < gp.nslices; ++si) {
      const g6_gemm_slice_t &s = gp.slices[si];

      // Reset sync counters between slices (preserves NA_X in narrow SRAM!)
      if (si > 0) {
        open();
        full_reset_barrier();
        wunits = 0; f17 = 0; f18 = 0;
      }

      // Weight + scale DMA for slice si
      open();
      uint32_t w_chunk = uint32_t(chunks.size() - 1);
      uint32_t w_off   = uint32_t(chunks.back().size());
      dma(2, 10u + si, s.total_bytes, false);
      patches.push_back({w_chunk, w_off, 2u, si, 0u, s.p1_off, s.total_bytes});

      // Compute chunk: GEMM + scale receive + fp16*fp16->fp32
      open();
      gen::Plan pl = P;
      pl.K = gp.K_pad;
      pl.N = s.N;
      pl.bits = gp.bits;
      pl.cores = s.cores;
      pl.cells = s.cells;
      pl.rows = G6_GEMM_ROWS;
      pl.wbase = gp.na_w_ring;
      pl.obase = gp.na_raw;
      pl.act = gp.na_x;
      pl.scale = 1.0f / HEADROOM;

      gemm_mrow(pl, gp.M, gp.K_pad * 2u);
      recv_tile_bytes(gp.na_sc, s.sc_tile_bytes);
      scale_to_f32(s, gp.M);
      wait_all();
      fence(0xffff, FPlain);
      full_reset_barrier();

      // Output DMA chunk: 16 tiles -> strided row-major [M, N_pad] fp32 on host
      open();
      uint32_t o_chunk = uint32_t(chunks.size() - 1);
      const uint32_t tile_total_bytes = gp.M * s.out_row_bytes;
      const uint32_t tile_beats = tile_total_bytes / 64u;
      gen::need(tile_total_bytes % 64u == 0u, "out tile bytes must be multiple of 64");

      for (uint32_t t = 0; t < 16u; ++t) {
        freetile::RingTransmitDesc x;
        x.header.tile_mask = 1u << t;
        x.header.seq = seq++;
        x.source.base = gp.na_y;
        x.source.loops[0] = {64, tile_beats - 1u, true};
        x.source.tail_bytes_m1 = x.source.beat_bytes_m1 = 63;
        x.produce_a = {true, 0};
        x.produce_b = {true, 1};
        x.watchers[0].flag = 17;
        x.watchers[0].target = int32_t(t);
        x.watchers[0].enable = true;
        x.channel_mask = 1;
        x.target_mask = freetile::kRingSharedMemoryTarget;
        put(x);

        uint32_t d_off = uint32_t(chunks.back().size());
        dma_out_mrow(100u + si * 16u + t, gp.M, s.out_row_bytes, host_row_bytes);
        uint32_t host_off = (s.col0 + t * s.n_per_tile) * 4u;
        patches.push_back({o_chunk, d_off, 3u, si, t, host_off, tile_total_bytes});

        freetile::RingOutfeedDesc f;
        f.seq = seq++;
        f.bytes = tile_total_bytes;
        f.channel_mask = 1;
        Bytes b; std::string e;
        gen::need(freetile::encode_ring_outfeed(prof, f, &b, nullptr, &e), e.c_str());
        g6::put(b.data(), 301, 3, 0);
        raw(b);
        drain_fence(2u * t + 1u);
      }
    }

    // Epilog
    open();
    wait_all();
    fence(0xffff, FPlain);
    sync_reg(0xffff, 32);
    fence(0xffff, FReg);
    sleep_sync();
    fence(0xffff, FEnd);
    halt();
  }

private:
  void full_reset_barrier() {
    barrier(0xffff, 0xff, true);
    fence(0xffff, FStart);
    barrier(0xffff, 0xf9, false);
  }

  void recv_tile_bytes(uint32_t dst_addr, uint32_t tile_bytes) {
    const uint32_t beats = tile_bytes / 64u;
    const Ring r{1u, 14u, beats * 16u};
    pop(false, r, wunits);
    infeed(false, r, 2u, 0xffffu, 2u, wunits);
    wunits += r.units;
    for (uint32_t t = 0; t < 16u; ++t) {
      freetile::RingReceiveDesc d;
      d.header.tile_mask = 1u << t;
      d.header.seq = seq++;
      d.destination.base = dst_addr;
      d.destination.loops[0] = {64, beats - 1u, true};
      d.destination.tail_bytes_m1 = d.destination.beat_bytes_m1 = 63;
      d.produce = {true, 0};
      d.channel_mask = 2;
      d.filter_a = {1, 0};
      d.filter_b = {t * tile_bytes, 0, (15u - t) * tile_bytes};
      d.core_mask = 1;
      put(d);
    }
    ++f17;
    wait_all();
    fence(0xffff, FPlain);
    barrier(0xffff, 0xf9, false);
  }

  void gemm_mrow(const gen::Plan &pl, uint32_t M, uint32_t act_row_bytes) {
    P = pl;
    const uint32_t ch = P.chunk();
    const uint32_t beat = P.cells * 4u;
    const uint32_t passes = P.passes();
    const uint32_t out_tile_row = gp.bits == 1u ? 2u * G6_GEMM_1BIT_R : P.cores * P.cells * 2u;   // 1 bit: as the plan's raw_row_bytes
    const uint32_t turns = passes * P.cores;

    const Ring r{ch / 64u, 16u, turns * 16u};
    pop(false, r, wunits);
    infeed(false, r, 2u, 0xffffu, r.grp > 1u ? 2u : 1u, wunits);
    wunits += r.units;
    f17 += turns;

    for (uint32_t t = 0; t < 16u; ++t) {
      const uint32_t tmask = 1u << t;
      freetile::RingReceiveDesc d;
      d.header.tile_mask = tmask;
      d.header.seq = seq++;
      d.destination.base = P.wbase;
      d.destination.loops[0] = {64, ch / 64u - 1u, true};
      d.destination.loops[1] = {int32_t(ch), P.cores - 1u, true};
      d.destination.loops[2] = {0, passes - 1u, false};
      d.destination.ring_loop = 2;
      d.destination.ring_size = ch * P.cores;
      d.destination.tail_bytes_m1 = d.destination.beat_bytes_m1 = 63;
      d.produce = {true, 2};
      for (uint32_t c = 0; c < P.cores; ++c) {
        auto &w = d.watchers[c];
        w.flag = 13; w.loop = 2; w.target = -1; w.increment = 1; w.enable = true; w.sub_flag = c; w.destination = true;
      }
      d.channel_mask = 2;
      d.filter_a = {7, 1};
      d.filter_b = {t * ch, 15u * ch, (15u - t) * ch};
      d.core_mask = 1;
      put(d);

      for (uint32_t c = 0; c < P.cores; ++c) base_reg(tmask, 0, 1u << c, P.wbase + c * ch);

      freetile::NarrowToWideDesc n;
      n.header.tile_mask = tmask;
      n.header.seq = seq++;
      n.header.base_register_enable = 1;
      n.source.loops[0] = {int32_t(beat), ch / beat - 1u, true};
      n.source.loops[1] = {0, passes - 1u, false};
      n.source.ring_loop = 1;
      n.source.ring_size = ch * P.cores;
      n.source.tail_bytes_m1 = n.source.beat_bytes_m1 = beat - 1u;
      n.destination.loops[0] = {1, P.rows - 1u, true};
      n.destination.loops[1] = {0, passes - 1u, false};
      n.destination.ring_loop = 1;
      n.destination.ring_size = P.rows;
      n.destination.tail_bytes_m1 = n.destination.beat_bytes_m1 = P.cells * 4u - 1u;
      n.produce = {true, 1};
      n.watchers[0].flag = 14; n.watchers[0].loop = 1; n.watchers[0].target = 1; n.watchers[0].increment = 1; n.watchers[0].enable = true;
      {
        auto &w = n.watchers[1];
        w.flag = 1; w.unknown_flag = true; w.loop = 1; w.target = -1; w.increment = 1; w.enable = true; w.destination = true;
      }
      n.cell_stride = {1, P.cells * 4u - 1u, P.cells * 4u - 1u, P.cells - 1u, 1, 0, 0};
      n.conversion = 1;
      n.zero_point = P.zero();
      n.source_bits_log2 = (P.bits == 4u) ? 2u : (P.bits == 2u) ? 1u : 0u;   // the width code: 2 = 4 bits, 1 = 2 bits, 0 = 1 bit
      n.core_mask = (1u << P.cores) - 1u;
      put(n);

      if (t == 0) {
        for (uint32_t c = 0; c < P.cores; ++c) base_reg(0xffff, 2, 1u << c, P.obase + c * P.cells * 2u);
        freetile::TensorOpDesc o;
        o.opcode = freetile::TensorOpcode::MAC;
        o.header.tile_mask = 0xffff;
        o.header.seq = seq++;
        o.header.base_register_enable = freetile::kOutputBaseRegisterEnable;
        o.trips[0] = P.rows - 1u;
        o.trips[1] = M - 1u;
        const uint32_t G = gp.groups, pg = passes / G;                  // loop 3: a partial sum for every group of inputs, written one after the other
        o.trips[2] = pg - 1u;
        o.trips[3] = G - 1u;
        o.activation.base = P.act;
        o.activation.loops[0] = {4, P.rows - 1u, true};
        o.activation.loops[1] = {M > 1u ? int32_t(act_row_bytes) : 0, M - 1u, M > 1u};
        o.activation.loops[2] = {int32_t(P.rows * 4u), pg - 1u, true};
        if (G > 1u) o.activation.loops[3] = {int32_t(P.rows * 4u * pg), G - 1u, true};
        o.activation.tail_bytes_m1 = o.activation.beat_bytes_m1 = 3;
        const uint32_t ob = P.cells * 2u;
        o.output.loops[0] = {int32_t(ob), 0, true};
        o.output.loops[1] = {M > 1u ? int32_t(out_tile_row) : 0, M - 1u, M > 1u};
        if (G > 1u) o.output.loops[2] = {int32_t(out_tile_row * M), G - 1u, true};
        o.output.tail_bytes_m1 = o.output.beat_bytes_m1 = ob - 1u;
        o.weight.loops[0] = {4, P.rows - 1u, true};
        o.weight.loops[1] = {0, M - 1u, false};
        o.weight.loops[2] = {0, pg - 1u, false};
        if (G > 1u) o.weight.loops[3] = {0, G - 1u, false};
        o.weight.ring_loop = 2;
        o.weight.ring_size = P.rows * 4u;
        o.accumulator.base = 128;
        o.accumulator.loops[0] = {0, P.rows - 1u, false};
        o.accumulator.loops[1] = {M > 1u ? 4 : 0, M - 1u, M > 1u};
        o.accumulator.loops[2] = {0, pg - 1u, false};
        if (G > 1u) { o.accumulator.loops[3] = {0, G - 1u, false}; if (M == 1u) { o.accumulator.ring_loop = 3; o.accumulator.ring_size = 4; } }
        o.produce_output = {true, 2};
        o.produce_weight = {true, 2};
        o.produce_accumulator = {true, 2};
        auto &w = o.watchers[0];
        w.flag = 13; w.unknown_flag = true; w.loop = 2; w.target = 1; w.increment = 1; w.enable = true;
        o.mode_2219 = true;
        o.mode_2220 = 1;
        o.mode_2222 = false;
        o.core_mask = (1u << P.cores) - 1u;
        o.activation_type = freetile::OperandType::FP16;
        o.weight_type = freetile::OperandType::BF16;
        o.gemm_loop_depth = 3;
        o.reduction_loop_mask = 5;
        o.active_cells_a_m1 = o.active_cells_b_m1 = P.cells - 1u;
        o.output_type = freetile::OutputType::FP16;
        std::memcpy(&o.scale_bits, &P.scale, 4);
        o.clamp_max_bits = 0x7f800000;
        o.clamp_min_bits = 0xff800000;
        put(o);
      }
    }
    wait_all();
    fence(0xffff, FPlain);
    barrier(0xffff, 0xf9, false);
  }

  // Vectorized M-row fp16 * fp16(scale) -> fp32 across all n_per_tile channels (groups of up to 4 cores x 8 ch = 32 ch)
  void scale_to_f32(const g6_gemm_slice_t &s, uint32_t M) {
    uint32_t ch = 0;
    while (ch < s.n_per_tile) {
      uint32_t rem_ch = s.n_per_tile - ch;
      uint32_t nc = (rem_ch >= 32u) ? 4u : (rem_ch / 8u);
      gen::need(nc >= 1u && nc <= 4u && (rem_ch % 8u) == 0u, "n_per_tile must be multiple of 8");
      const bool last_op = (ch + nc * 8u == s.n_per_tile);
      const uint32_t off16 = ch * 2u;
      const uint32_t off32 = ch * 4u;

      for (uint32_t c = 0; c < nc; ++c) {
        base_reg(0xffff, 0, 1u << c, gp.na_raw + off16 + c * 16u);
        base_reg(0xffff, 1, 1u << c, gp.na_sc  + off16 + c * 16u);
        base_reg(0xffff, 2, 1u << c, gp.na_y   + off32 + c * 32u);
      }
      freetile::TensorOpDesc o;
      o.opcode = freetile::TensorOpcode::PARALLEL_DOT_PRODUCT;
      o.header.tile_mask = 0xffff;
      o.header.seq = seq++;
      o.header.base_register_enable = 7;
      const uint32_t G = gp.groups * (gp.bits == 1u ? 2u : 1u);          // y = sum over the groups of partial sum x scale, in f32. 1 bit: then the same again with the sums of the inputs, which lie right behind
      o.trips[0] = G - 1u;
      o.trips[1] = M - 1u;
      o.activation.loops[0] = {G > 1u ? int32_t(s.raw_row_bytes * M) : 16, G - 1u, true};
      o.activation.loops[1] = {M > 1u ? int32_t(s.raw_row_bytes) : 0, M - 1u, M > 1u};
      o.activation.tail_mask = 2;
      o.activation.tail_bytes_m1 = o.activation.beat_bytes_m1 = 15;
      o.weight.loops[0] = {G > 1u ? int32_t(s.n_per_tile * 2u) : 16, G - 1u, true};
      o.weight.loops[1] = {0, M - 1u, false};
      o.output.loops[0] = {32, 0, true};
      o.output.loops[1] = {M > 1u ? int32_t(s.out_row_bytes) : 0, M - 1u, M > 1u};
      o.output.tail_bytes_m1 = o.output.beat_bytes_m1 = 31;
      if (G > 1u) { o.reduction_loop_mask = 1; o.accumulator.loops[0] = {0, G - 1u, false}; o.accumulator.loops[2].trip = M - 1u; if (M > 1u) { o.accumulator.ring_loop = 2; o.accumulator.ring_size = 4; } o.produce_accumulator = {true, 2}; }   // as Rows::summing
      else { o.accumulator.loops[0].step = 1; o.accumulator.loops[1].trip = M - 1u; if (M > 1u) { o.accumulator.ring_loop = 1; o.accumulator.ring_size = 4; } }
      o.produce_output = {true, 1};
      o.mode_2220 = 1;
      o.mode_2222 = true;
      o.core_mask = (1u << nc) - 1u;
      o.activation_type = o.weight_type = freetile::OperandType::FP16;
      o.element_mode = 4;
      o.gemm_loop_depth = 1;
      o.active_cells_a_m1 = o.active_cells_b_m1 = 7;
      o.output_type = freetile::OutputType::FP32;
      const float back = HEADROOM; std::memcpy(&o.scale_bits, &back, 4);
      o.clamp_max_bits = 0x7f800000;
      o.clamp_min_bits = 0xff800000;
      put(o);
      if (last_op) barrier(0xffff, 0xf9, false);
      ch += nc * 8u;
    }
  }

  void dma_out_mrow(uint32_t slot, uint32_t M, uint32_t tile_row_bytes, uint32_t host_row_bytes) {
    T t(0xa40);
    t.set("seq", seq++);
    t.set("kind", 3);
    t.set("dram", slot);
    t.set("stride0", tile_row_bytes);
    if (M > 1u) {
      int64_t back = -int64_t(M - 1u) * int64_t(host_row_bytes);
      t.set("stride1", host_row_bytes);
      t.set("trip1", M - 1u);
      t.set("stride2", back);
      t.set("stride3", back);
      t.set("affects", 3);
    } else {
      t.set("affects", 1);
    }
    t.set("prod_bytes_m1", tile_row_bytes - 1u);
    t.set("cons_bytes_m1", tile_row_bytes - 1u);
    raw(t.b);
  }
};

} // namespace g6
