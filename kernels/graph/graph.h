// One step of the list, 128 bytes. The list starts at input 0 + 64 and ends with op G_END. Blocks for the matrix part (kernels/jit) and simple steps on the control core (ops_graph.c) in any order.
// Addresses: in units of 4 bytes, bit 31 set = output buffer, else input 0; bit 30 = weights, then in units of 64 bytes. Strides in f32 values. n is right-aligned: n[4] is the innermost dimension.
#pragma once
enum { G_RUN, G_FLUSH, G_COPY, G_ADD, G_SUB, G_MUL, G_DIV, G_RSQRT, G_SIGMOID, G_MEAN, G_SOFTMAX, G_BMM, G_SOFTHEADS, G_SPLAT8, G_EXP, G_SQRT, G_TANH, G_MAX, G_MIN, G_RMAX, G_LOG, G_SIN, G_COS, G_ERF, G_ABS, G_FLOOR, G_LT, G_LE, G_EQ, G_WHERE, G_ARGMAX, G_AT, G_TAKE, G_PUT, G_TURN, G_ATTENTION, G_NORM, G_SWIGLU, G_DELTA, G_HADAMARD, G_TOPK, G_LANES, G_SOFTLANES, G_GATHER, G_SUMS, G_END = -1 };
enum { G_HALF_A = 1, G_HALF_B = 2, G_HALF_Y = 4, G_BF16 = 8 };   // this operand has 16 bits per value in memory (fp16, with G_BF16 bf16): its strides count such values. Only G_COPY (a, y), G_PUT (y) and G_ATTENTION (k and v = b)
// G_SUMS: the input of a 1-bit matrix block. a [n3 rows, sa3 apart][n4 values] -> y: the rows, n0 apart (the rest of a row 0), then room for n1 x n3 x n2 values, then for every group of 128 inputs its sum / 64, n2 times each, as [n1 groups][n3 rows][n2]
struct g_step {
  int op; unsigned y, a, b;         // G_RUN: n = first chunk, chunks, offset of the places in input 0, places; a place = {chunk in the block, byte in the chunk, address, 0}, sorted by chunk
  int n[5], sa[5], sb[5], sy[5];    // G_FLUSH: n[4] values at a that the host has written. G_MEAN, G_SOFTMAX, G_RMAX (largest value): over n[4].
                                    // G_BMM: n = batch, rows, inner, columns, how often each batch of b is used; sa = batch, row, inner; sb = batch, inner, column; sy = batch, row, column
                                    // G_SOFTHEADS: a [n1 rows][n2 words][n3 heads] + mask b (strides sb1, sb2, the same for all heads) -> softmax over the words, same order. G_SPLAT8: y [n3 rows, stride sy3][n4][8] = a (strides sa3, sa4) x b[0], every value 8 times
                                    // G_LT, G_LE, G_EQ: 1 or 0. G_WHERE: y = a where b is not 0, the rest of y stays. G_ARGMAX: place of the (first) largest value over n[4].
                                    // G_AT: moves y (n[0] = 0), a (1) or b (2) of the NEXT step by the whole number at a, kept within 0..n[1], times n[2] values. Several in a row add up.
                                    // G_TAKE: y [n3][n4], stride sy3 = rows number a[sa3 x i] (kept within 0..n[1]) of the table b. n[2] = 0: f32, rows sb3 values apart; 1 or 2: rows sb3 BYTES apart, a step size (f32) and then whole numbers of 1 or 2 bytes;
                                    // 3: rows sb3 bytes apart, an fp16 scale for every n[0] values, then from the next 64 bytes on 2 bits per value (code - 2)
                                    // G_PUT: rows of y [..][n4], sy3 apart, number b[i] (left out if it is not in 0..n[1]) = a [n3, stride sa3][n4]
                                    // G_TURN: rotary position. a, y [n1 heads][n2 words][n4 values, side by side] (strides [1], [2]); b = cos and then sin, each [n2 words][n4 / 2]. n[3] = 0: first and second half belong together, 1: neighbours
                                    // G_ATTENTION: y = softmax(q k' x scale + mask) v over a cache. n = query heads, words, cached words, value size, query heads per cached head; a = q (sa0 head, sa1 word), b = k (sb0 head, sb1 word), y (sy0 head, sy1 word);
                                    // more[0] = v (sa2 head, sa3 word), more[1] = mask (sb2 word, sb3 cached word; -1e9 and less: never looked at), 0xffffffff = none, more[2] = room for 4 x (cached words + 64) + 1,024 + 2 x words values, more[3] = scale (f32)
                                    // G_NORM: y = a / sqrt(mean(a^2) + more[3] (f32)) over n[4], x b (stride sb4) if more[0] is 1. G_SWIGLU: y = a x sigmoid(a) x b
                                    // G_DELTA (gated delta net, linear attention): n = states to keep, words, heads, head size S (a multiple of 16), heads of q and k (used in turns). a = q (sa0 word, sa1 head), b = k (sb0, sb1), more[0] = v (sa2, sa3), more[1] = log gate, more[2] = beta, both [word][head],
                                    // more[3] = state [head][S][S], row number more[5][0] (0..sy2, sy0 apart) of several unless more[5] is 0xffffffff, more[4] = the new states, sy1 apart (the newest first; may be the old place). y = results [word][head][S], from sy3 on room for 576 + words x heads values. Per word: state = gate x state, d = beta (v - state k), state += d k', result = state q / sqrt(S)
                                    // G_HADAMARD: y [n3 rows, sy3 apart][n4] = a [sa3 apart] x the Hadamard matrix of size n4 (a power of 2, 64 or more) / sqrt(n4)
                                    // G_TOPK: y [n3 rows, sy3 apart][n2] = places of the n2 (at most 128) largest values of a [sa3 apart][n4], the largest first
                                    // Attention with the blocks of kernels/jit/attention.hpp. Lanes: query head h = cached head g x R + r lies in lane (r / cp) x 8 + g x cp + r % cp of a row; how = R | cp << 8 (cp: a cached head fills that many lanes)
                                    // G_LANES: y [n1 rows][n4 values][n2 lanes] = a [n0 heads][rows][values] (strides sa0, sa1). more[0] = how, then n3 empty rows; more[3] = 1: every cached head into all its cp lanes. y is fp16 with G_HALF_Y, a fp16 / bf16 with G_HALF_A
                                    // G_SOFTLANES: y = scores [n4 pieces][more[1] rows][n3 cached words][n2 lanes], in place: e^(score + mask - largest) x 16,384 for the first n0 rows and n1 cached words, b = mask (sb2 per row, sb3 per word; more[0] = 1: none), sums at a [n0][n2]
                                    // G_GATHER: y [n1 heads][n0 words][n4 values] (strides sy0, sy1) = sum of n3 parts of a [word, stride sa1][part, sa0; every 16 parts sa2][values][n2 lanes] / the sums at b; more[0] = how
  int half;
  unsigned log;                     // 0, or where in the output the cycle counter goes after the step (8 bytes)
  unsigned more[6];
};
