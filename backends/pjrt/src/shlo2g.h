// shlo2g.h: StableHLO as text -> the step list of our own JIT (backends/pytorch/g6_graph.h: g.json + w.bin). Plain C, no compiler of Google's.
// Built: add, subtract, multiply, divide, negate, rsqrt, dot_general (matrix x fixed matrix), reshape, transpose, broadcast_in_dim, constants. f32 only, one result.
// Everything else is an error with the step's name. 0 = fine; io lists inputs and outputs: "i|w|u|o type bytes place rank dims", w = a weight that arrives as an input (place = its values in w.bin), u = an input nobody reads.
#pragma once
#include <stddef.h>
int shlo2g(const char *prog_txt, const char *dir, char *err, size_t room);
