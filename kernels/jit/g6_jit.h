// g6_jit — C interface to the block builders: collects blocks (each one only once), writes them as one NPU program.
#pragma once
#include "g6_gemm_plan.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct g6_jit g6_jit;
enum { JIT_ADD, JIT_MUL, JIT_SWIGLU, JIT_SQUARES, JIT_SCALE, JIT_ROTATE };              // rows.hpp; the inputs of each block are listed there
enum { JIT_WEIGHTS = 254, JIT_OUTPUT = 255 };
typedef struct { unsigned chunk, off, what, bytes; } g6_jit_place;                        // the packet at chunk + off gets the address: input number `what` (or weights, output) + bytes
g6_jit *g6_jit_new(const char *shell_dir);                                                 // kernels/exprot_m16
int g6_jit_rows(g6_jit *j, int kind, unsigned per, unsigned head);                         // 16 rows of `per` values; head: values per head (JIT_ROTATE). Block number, or -1
enum { JIT_H_ROTATE, JIT_H_SCORES, JIT_H_MIX };                                            // attention with the heads side by side, order of a row: [head size][rep][8]
int g6_jit_heads(g6_jit *j, int kind, unsigned words, unsigned rep, unsigned head);
enum { JIT_A_SCORES, JIT_A_MIX, JIT_A_SCORES_SPREAD, JIT_A_MIX_SPREAD };                  // attention over many words, attention.hpp
int g6_jit_attention(g6_jit *j, int kind, unsigned cached, unsigned head, unsigned rep, unsigned words, float scale);
int g6_jit_matrix(g6_jit *j, unsigned rows, unsigned K, unsigned N, unsigned bits);        // y [rows][N_pad] = x [rows][K_pad] x weights. Block number, or -1
int g6_jit_matrix_blocks(g6_jit *j, unsigned rows, unsigned K, unsigned N, unsigned bits, unsigned group);   // the same with one scale per `group` inputs (GGUF blocks), 0 = one per row
const g6_gemm_plan_t *g6_jit_plan(const g6_jit *j, int block);
void g6_jit_block(const g6_jit *j, int block, unsigned *first_chunk, unsigned *chunks, const g6_jit_place **places, unsigned *n);
int g6_jit_write(g6_jit *j, const char *p0, const char *dir);                              // 0 = written: desc.bin, p0.bin, p2.bin
const char *g6_jit_error(void);
void g6_jit_free(g6_jit *j);
#ifdef __cplusplus
}
#endif
