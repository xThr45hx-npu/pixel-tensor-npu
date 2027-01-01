// g6_graph — a PyTorch model, taken apart into its basic steps, as ONE call on the G6 NPU. In C, no Python at run time and no compiler of Google's in between.
// Input: a folder with g.json (steps) and w.bin (f32), written by backends/pytorch/export. The NPU's instructions are written here while the model loads (kernels/jit).
#pragma once
#include <stddef.h>
#include <stdint.h>
#include "npu_g6.h"
typedef struct g6_graph g6_graph;
typedef struct g6_memory g6_memory;
enum { G6_GRAPH_STATES = 512, G6_GRAPH_RESULTS = 512 };
// Environment G6_GRAPH_BITS=8: matrices that are not made for 4 bits are stored as two 4-bit digits (8 bits, twice the reading). Default 4: they are rounded to 4 bits.
g6_graph *g6_graph_open(g6_dev *d, const char *shell_dir, const char *p0_file, const char *model_dir, int keep);   // shell_dir: kernels/exprot_m16, p0_file: from kernels/jit/build_p0.sh. keep = 1: every step on its own, all results stay readable (for finding a wrong step); 2: groups of steps, results stay readable. NULL: see g6_graph_error
// The same with weights that are in memory already, for a host with many programs. Packed matrices are found by what is in them: programs that use the same weights in the same order share one packed copy on the NPU, and one file.
// A host whose weights are not f32 (GGUF) leaves w out and gives fetch: every weight is asked for when it is packed and forgotten right after, so the whole model is never in memory as f32.
typedef struct {
  const float *w; long values;                                    // instead of w.bin, needed only during g6_graph_open_from
  const char *folder;                                             // where packed weights are kept, NULL or "" = nowhere
  uint64_t (*hash)(void *user, long at, long n); void *user;      // of n values from place `at` on, NULL = calculated here; needed with fetch
  int (*fetch)(void *user, long at, long n, float *to);           // 0 = done. Called from several threads
  int (*grid)(void *user, long at);                               // does the weight at `at` lie on the 4-bit grid: 1, 0, or -1 = look
  const char *steps; size_t steps_length;                         // instead of g.json
  g6_memory *memory;                                              // the caches lie in this memory (g6_memory_new), at the places that the steps give: ["state", name, number, dims, byte, 1 = fp16, 2 = bf16]
  // Weights that are small whole numbers with one fp16 scale per block of inputs (GGUF Q1_0, Q2_0, Q4_0) go to the NPU as they are, without loss. NULL = none
  int (*blocks)(void *user, long at, int *bits);                  // the weight at `at`: inputs per scale (a multiple of 32) and bits = 2 (-2..1), 4 (-8..7) or 1 (-1 or +1, a scale per 128 inputs); 0 = not such a weight
  void (*block_row)(void *user, long at, long row, int8_t *q, uint16_t *scales);   // one row of it. Called from several threads
} g6_graph_weights;
g6_graph *g6_graph_open_from(g6_dev *d, const char *shell_dir, const char *p0_file, const char *model_dir, int keep, const g6_graph_weights *from);   // nothing is written to the folder until g6_graph_save
int g6_graph_save(g6_graph *g, unsigned long long most);          // writes the packed weights into the folder and keeps it below `most` bytes, the longest unused files go first; 0 = done
const char *g6_graph_file(const g6_graph *g);                     // that file's path, "" = none
size_t g6_graph_packed_bytes(const g6_graph *g);
uint64_t g6_graph_hash(const void *p, size_t bytes);              // the hash used when there is no function of the caller's
float *g6_graph_input(g6_graph *g, int i, size_t *values);       // write the input here, then run
int g6_graph_run(g6_graph *g);                                    // one NPU call; 0 = right
const float *g6_graph_output(g6_graph *g, size_t *values);         // the first result
const float *g6_graph_result(g6_graph *g, int i, size_t *values);  // result i; NULL = there is none
long g6_graph_value(g6_graph *g, int step, const char **name, const char **kind, float *dst, long room);   // keep = 1: result number `step` of the model, in order; returns the number of values, 0 = not a computed value, -1 = past the end
long g6_graph_key(g6_graph *g, int step);                         // where PyTorch's result for it starts in w.bin (f32 values)
void g6_graph_info(const g6_graph *g, int *steps, int *npu_steps, int *tiles, int *copies, size_t *out_bytes);
double g6_graph_cycles(g6_graph *g, int op, int *count, int *backwards);   // control-core cycles of all steps of this kind (kernels/graph/graph.h) in the last run; the counter stands still while the core waits for a block. backwards: steps left out because their timer went backwards or is missing
int g6_graph_from_file(const g6_graph *g);                         // where the packed weights came from: 0 = packed just now, 1 = a file, 2 = another program that is loaded has them
const char *g6_graph_error(void);
// States: memory on the NPU that keeps its values between runs (attention caches). In g.json: ["state", name, number, dims]; a step "update.default" with its last argument 1 writes into one.
float *g6_graph_state(g6_graph *g, int i, size_t *values);        // where the host sees state i. After writing there: g6_graph_state_written, before the next run
void g6_graph_state_written(g6_graph *g);
g6_memory *g6_graph_memory(g6_graph *g);                          // the memory g works in; give it back with g6_memory_drop
// Caches that belong to the host (llama.cpp): it has its buffers already, and the NPU gets to work right in them.
typedef struct { void *at; size_t bytes; long from; } g6_window;  // `bytes` at the host's address `at` (page-aligned); from: filled in, the byte where they start for the steps
g6_memory *g6_memory_new(g6_dev *d);
int g6_memory_lay(g6_memory *m, g6_window *w, int n);             // from now on these pieces are NPU memory, with what is in them, and nothing else is. Programs made before have to be made again. 0 = done
void g6_memory_remove(g6_memory *m, void *at, size_t bytes);      // before the host gives these addresses back
void g6_memory_written(g6_memory *m);                             // the host has written into them
int g6_graph_join(g6_graph *g, g6_memory *m);                     // g works in m from now on. For programs with the same states (number, order, sizes), for example one that reads a prompt and one that writes: they see the same caches. 0 = done
void g6_memory_drop(g6_memory *m);
void g6_graph_close(g6_graph *g);
