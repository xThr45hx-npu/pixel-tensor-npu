// One step of the list, 128 bytes. The list starts at input 0 + 64 and ends with op G_END. Blocks for the matrix part (kernels/jit) and simple steps on the control core (ops_graph.c) in any order.
// Addresses: bytes, bit 31 set = output buffer, bit 30 = weights, else input 0. Strides in f32 values. n is right-aligned: n[4] is the innermost dimension.
#pragma once
enum { G_RUN, G_FLUSH, G_COPY, G_ADD, G_SUB, G_MUL, G_DIV, G_RSQRT, G_SIGMOID, G_MEAN, G_SOFTMAX, G_BMM, G_SOFTHEADS, G_SPLAT8, G_EXP, G_SQRT, G_TANH, G_MAX, G_MIN, G_RMAX, G_LOG, G_SIN, G_COS, G_ERF, G_ABS, G_FLOOR, G_LT, G_LE, G_EQ, G_WHERE, G_ARGMAX, G_AT, G_TAKE, G_END = -1 };
struct g_step {
  int op; unsigned y, a, b;         // G_RUN: n = first chunk, chunks, offset of the places in input 0, places; a place = {chunk in the block, byte in the chunk, address, 0}, sorted by chunk
  int n[5], sa[5], sb[5], sy[5];    // G_FLUSH: n[4] values at a that the host has written. G_MEAN, G_SOFTMAX, G_RMAX (largest value): over n[4].
                                    // G_BMM: n = batch, rows, inner, columns, how often each batch of b is used; sa = batch, row, inner; sb = batch, inner, column; sy = batch, row, column
                                    // G_SOFTHEADS: a [n1 rows][n2 words][n3 heads] + mask b (strides sb1, sb2, the same for all heads) -> softmax over the words, same order. G_SPLAT8: y [n3 rows, stride sy3][n4][8] = a (strides sa3, sa4) x b[0], every value 8 times
                                    // G_LT, G_LE, G_EQ: 1 or 0. G_WHERE: y = a where b is not 0, the rest of y stays. G_ARGMAX: place of the (first) largest value over n[4].
                                    // G_AT: moves y (n[0] = 0), a (1) or b (2) of the NEXT step by the whole number at a, kept within 0..n[1], times n[2] values. Several in a row add up.
                                    // G_TAKE: y [n3][n4], stride sy3 = rows number a[sa3 x i] (kept within 0..n[1]) of the table b. n[2] = 0: f32, rows sb3 values apart; 1 or 2: rows sb3 BYTES apart, a step size (f32) and then whole numbers of 1 or 2 bytes
  int free;
  unsigned log;                     // 0, or where in the output the cycle counter goes after the step (8 bytes)
  int pad[6];
};
