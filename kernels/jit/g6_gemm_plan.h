/* SPDX-License-Identifier: Apache-2.0
 * g6_gemm_plan.h — Pure-C99 Tensor G6 general M x K x N (4-bit / 2-bit) matrix block planner.
 * Shared by the pure-C weight packer (g6_gemm_pack.h) and the C++ FreeTPU emitter (g6_gemm_gen.hpp).
 */
#ifndef G6_GEMM_PLAN_H
#define G6_GEMM_PLAN_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define G6_GEMM_MAX_SLICES 32
#define G6_GEMM_NARROW_MAX 655360u /* 640 KB per tile */
#define G6_GEMM_1BIT_R 192u          /* 1 bit: places per row of partial sums = the most outputs a tile has in one part (6 cores x 32 cells) */
#define G6_GEMM_ROWS       16u     /* wide rows per pass (2 * 16 = 32 K-elements/pass) */

typedef struct {
    uint32_t col0;             /* starting output column in [0, N_pad) */
    uint32_t N;                /* slice output width = 16 * cores * cells */
    uint32_t cores;            /* 1..6 */
    uint32_t cells;            /* 16 or 32 */
    uint32_t n_per_tile;       /* cores * cells (16..192) */
    uint32_t chunk_bytes;      /* cells * 2 * rows * bits / 8 (multiple of 64) */
    uint32_t w_bytes;          /* K_pad * N * bits / 8 */
    uint32_t sc_tile_bytes;    /* align64(n_per_tile * 2): 64..384 B per tile */
    uint32_t sc_total_bytes;   /* 16 * sc_tile_bytes */
    uint32_t total_bytes;      /* w_bytes + sc_total_bytes (one DMA per slice) */
    uint32_t p1_off;           /* byte offset of this slice inside packed weight blob */
    uint32_t raw_row_bytes;    /* n_per_tile * 2 (fp16 row stride on tile) */
    uint32_t out_row_bytes;    /* n_per_tile * 4 (fp32 row stride on tile, multiple of 64) */
} g6_gemm_slice_t;

typedef struct {
    uint32_t M;                /* rows (1..64, subject to narrow SRAM) */
    uint32_t K;                /* user input dim (>= 1) */
    uint32_t N;                /* user output dim (>= 1) */
    uint32_t bits;             /* 4, 2 or 1 */
    uint32_t zp;               /* 8 for 4-bit, 2 for 2-bit */
    uint32_t K_pad;            /* align64(max(K, 64)) -> passes = K_pad / 32 >= 2 */
    uint32_t N_pad;            /* align256(N) */
    uint32_t passes;           /* K_pad / 32 */
    uint32_t act_floats;       /* align512(M * K_pad) for Gen::activations(even) */
    uint32_t act_in_bytes;     /* act_floats * 4 (f32 host input DMA size) */
    uint32_t out_bytes;        /* M * N_pad * 4 (f32 row-major host output size) */
    uint32_t nslices;          /* 1..G6_GEMM_MAX_SLICES */
    g6_gemm_slice_t slices[G6_GEMM_MAX_SLICES];
    uint32_t total_w_bytes;    /* sum of slice total_bytes */
    /* Narrow SRAM layout (shared across all slices; X stays resident at 0!) */
    uint32_t na_x;             /* 0 */
    uint32_t na_raw;           /* raw fp16 GEMM output: M * max_raw_row_bytes */
    uint32_t na_sc;            /* fp16 per-row scales: max_sc_tile_bytes */
    uint32_t na_y;             /* fp32 scaled output: M * max_out_row_bytes */
    uint32_t na_w_ring;        /* double-buffered weight ring: 2 * max(cores * chunk_bytes) */
    uint32_t na_top;           /* peak narrow SRAM/tile (including prefix tmp) */
    uint32_t group;            /* inputs that share a scale: K_pad = one scale per row, else 32, 64, 128, .. (GGUF blocks) */
    uint32_t groups;           /* K_pad / group: partial sums and scales per output */
} g6_gemm_plan_t;

static inline uint32_t g6_align_up(uint32_t v, uint32_t a) {
    return (v + a - 1u) / a * a;
}

/* Compute plan for arbitrary (M, K, N, bits). group: inputs per scale (a multiple of 32 that divides K), 0 = one scale per row. Returns 0 on success, -1 on invalid/OOM. */
static inline int g6_gemm_make_plan_blocks(g6_gemm_plan_t *p, uint32_t M, uint32_t K, uint32_t N, uint32_t bits, uint32_t group) {
    if (!p || M == 0 || K == 0 || N == 0 || (bits != 4u && bits != 2u && bits != 1u)) return -1;   /* 1: one bit per weight, read as -1 or 0 (zero point 1); only with group scales */
    if (bits == 1u && !group) return -1;
    uint32_t K_pad = g6_align_up(K < 64u ? 64u : K, 64u);
    uint32_t N_pad = g6_align_up(N, 256u);
    /* 1 bit: the NPU reads a weight as -1 or 0, the model means -1 or +1: y = sum over the groups of 2 s T + s X, X = the sum of the group's inputs.
     * The host puts X behind the inputs: [x: M * K_pad][room for the partial sums T: groups * M * R][X / 64, R times each, as [group][row][R]: groups * M * R], all f32, R = G6_GEMM_1BIT_R. */
    if (bits == 1u && (group != 128u || K_pad % 128u)) return -1;
    uint32_t act_floats = g6_align_up(M * K_pad + (bits == 1u ? 2u * (K_pad / 128u) * M * G6_GEMM_1BIT_R : 0u), 512u);

    p->M = M;
    p->K = K;
    p->N = N;
    p->bits = bits;
    p->zp = (bits == 4u) ? 8u : (bits == 2u) ? 2u : 1u;   /* 1 bit: the NPU takes 1 off, so a weight is -1 or 0 */
    p->K_pad = K_pad;
    p->N_pad = N_pad;
    p->passes = K_pad / (2u * G6_GEMM_ROWS);
    if (group && (group % 32u || K % group || K_pad != K)) return -1;
    p->group = group ? group : K_pad;
    p->groups = K_pad / p->group;
    p->act_floats = act_floats;
    p->act_in_bytes = act_floats * 4u;
    p->out_bytes = M * N_pad * 4u;
    p->nslices = 0;

    uint32_t col = 0, rem = N_pad, p1_off = 0;
    uint32_t max_raw = 0, max_sc = 0, max_y = 0, max_wring = 0;

    while (rem > 0) {
        if (p->nslices >= G6_GEMM_MAX_SLICES) return -1;
        uint32_t cores, cells;
        if (rem >= 3072u) {
            cores = 6u; cells = 32u;
        } else if ((rem % 512u) == 0u) {
            cores = rem / 512u; cells = 32u; /* 512..2560 */
        } else if (rem <= 1536u) {
            cores = rem / 256u; cells = 16u; /* 256, 768, 1280 */
        } else {
            /* 1792, 2304, 2816 -> emit (rem - 256) at cells=32, leaving 256 next */
            cores = (rem - 256u) / 512u; cells = 32u;
        }

        g6_gemm_slice_t *s = &p->slices[p->nslices++];
        s->col0           = col;
        s->cores          = cores;
        s->cells          = cells;
        s->n_per_tile     = cores * cells;
        s->N              = 16u * s->n_per_tile;
        s->chunk_bytes    = cells * 2u * G6_GEMM_ROWS * bits / 8u;
        s->w_bytes        = (uint32_t)((uint64_t)K_pad * s->N * bits / 8u);
        s->sc_tile_bytes  = g6_align_up(s->n_per_tile * 2u * p->groups * (bits == 1u ? 2u : 1u), 64u);   /* 1 bit: 2 s for every group, then s for every group */
        s->sc_total_bytes = 16u * s->sc_tile_bytes;
        s->total_bytes    = s->w_bytes + s->sc_total_bytes;
        s->p1_off         = p1_off;
        s->raw_row_bytes  = bits == 1u ? 2u * G6_GEMM_1BIT_R : s->n_per_tile * 2u;   /* 1 bit: the same for every part, as the sums of the inputs behind them */
        if (s->n_per_tile > G6_GEMM_1BIT_R) return -1;
        s->out_row_bytes  = s->n_per_tile * 4u;

        if ((s->chunk_bytes % 64u) != 0u || (s->out_row_bytes % 64u) != 0u) return -1;

        uint32_t raw_b = M * p->groups * s->raw_row_bytes;
        uint32_t y_b   = M * s->out_row_bytes;
        uint32_t wr_b  = 2u * cores * s->chunk_bytes;
        if (raw_b > max_raw) max_raw = raw_b;
        if (s->sc_tile_bytes > max_sc) max_sc = s->sc_tile_bytes;
        if (y_b > max_y) max_y = y_b;
        if (wr_b > max_wring) max_wring = wr_b;

        col += s->N;
        rem -= s->N;
        p1_off += s->total_bytes;
    }

    p->total_w_bytes = p1_off;

    /* Narrow SRAM layout:
     *   [0 .. 2*act_floats) : X fp16 (resident across all slices!)
     *   During Gen::prefix(), tmp = [2*act_floats .. 2*act_floats + (act_floats/16)*2)
     *   After prefix(), tmp is dead and reused by raw/sc/y/w_ring.
     */
    const uint32_t x_end = g6_align_up(2u * act_floats, 64u);
    const uint32_t prefix_peak = g6_align_up(2u * act_floats + (act_floats / 16u) * 2u, 64u);
    p->na_x      = 0u;
    p->na_raw    = bits == 1u ? 2u * M * K_pad : x_end;   /* 1 bit: inside the input area, right before the sums of the inputs */
    p->na_sc     = bits == 1u ? x_end : g6_align_up(p->na_raw + max_raw, 64u);
    p->na_y      = g6_align_up(p->na_sc  + max_sc,  64u);
    p->na_w_ring = g6_align_up(p->na_y   + max_y,   64u);
    uint32_t body_peak = g6_align_up(p->na_w_ring + max_wring, 64u);
    p->na_top = body_peak > prefix_peak ? body_peak : prefix_peak;

    return (p->na_top <= G6_GEMM_NARROW_MAX) ? 0 : -1;
}

static inline int g6_gemm_make_plan(g6_gemm_plan_t *p, uint32_t M, uint32_t K, uint32_t N, uint32_t bits) { return g6_gemm_make_plan_blocks(p, M, K, N, bits, 0u); }

#ifdef __cplusplus
}
#endif

#endif /* G6_GEMM_PLAN_H */
