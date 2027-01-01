// g6_graph — a PyTorch model, taken apart into its basic steps, as ONE call on the G6 NPU. In C, no Python at run time and no compiler of Google's in between.
// Input: a folder with g.json (steps) and w.bin (f32), written by backends/pytorch/export. The NPU's instructions are written here while the model loads (kernels/jit).
#pragma once
#include <stddef.h>
#include <stdint.h>
#include "npu_g6.h"
typedef struct g6_graph g6_graph;
typedef struct g6_memory g6_memory;
enum { G6_GRAPH_STATES = 512 };
// Environment G6_GRAPH_BITS=8: matrices that are not made for 4 bits are stored as two 4-bit digits (8 bits, twice the reading). Default 4: they are rounded to 4 bits.
g6_graph *g6_graph_open(g6_dev *d, const char *shell_dir, const char *p0_file, const char *model_dir, int keep);   // shell_dir: kernels/exprot_m16, p0_file: from kernels/jit/build_p0.sh. keep = 1: every step on its own, all results stay readable (for finding a wrong step); 2: groups of steps, results stay readable. NULL: see g6_graph_error
g6_graph *g6_graph_open_from(g6_dev *d, const char *shell_dir, const char *p0_file, const char *model_dir, int keep, const char *packed, uint64_t key);   // the packed weights come from the file `packed` if it was written for the same steps and the same key (the caller's hash of w.bin). Nothing is written until g6_graph_save
int g6_graph_save(g6_graph *g);                                   // writes that file; 0 = done
float *g6_graph_input(g6_graph *g, int i, size_t *values);       // write the input here, then run
int g6_graph_run(g6_graph *g);                                    // one NPU call; 0 = right
const float *g6_graph_output(g6_graph *g, size_t *values);         // the first result
const float *g6_graph_result(g6_graph *g, int i, size_t *values);  // result i, at most 16; NULL = there is none
long g6_graph_value(g6_graph *g, int step, const char **name, const char **kind, float *dst, long room);   // keep = 1: result number `step` of the model, in order; returns the number of values, 0 = not a computed value, -1 = past the end
long g6_graph_key(g6_graph *g, int step);                         // where PyTorch's result for it starts in w.bin (f32 values)
void g6_graph_info(const g6_graph *g, int *steps, int *npu_steps, int *tiles, int *copies, size_t *out_bytes);
double g6_graph_cycles(g6_graph *g, int op, int *count, int *backwards);   // control-core cycles of all steps of this kind (kernels/graph/graph.h) in the last run; the counter stands still while the core waits for a block. backwards: steps left out because their timer went backwards or is missing
int g6_graph_from_file(const g6_graph *g);                         // 1: the packed weights came from w.packed
const char *g6_graph_error(void);
// States: memory on the NPU that keeps its values between runs (attention caches). In g.json: ["state", name, number, dims]; a step "update.default" with its last argument 1 writes into one.
float *g6_graph_state(g6_graph *g, int i, size_t *values);        // where the host sees state i. After writing there: g6_graph_state_written, before the next run
void g6_graph_state_written(g6_graph *g);
g6_memory *g6_graph_memory(g6_graph *g);                          // the memory g works in; give it back with g6_memory_drop
int g6_graph_join(g6_graph *g, g6_memory *m);                     // g works in m from now on. For programs with the same states (number, order, sizes), for example one that reads a prompt and one that writes: they see the same caches. 0 = done
void g6_memory_drop(g6_memory *m);
void g6_graph_close(g6_graph *g);
