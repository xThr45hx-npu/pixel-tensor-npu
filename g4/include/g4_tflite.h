// g4_tflite — find what libnpu_g4 needs in a compiled Google Tensor tflite (and the constants of a CPU-side one).
//
// A compiled tflite holds one subgraph per entry point, each a single edgetpu custom op: its custom options are the
// DGC0 descriptor and its constant inputs are the program's external segments ("darwinn_external_parameter_k": a
// 0x100-byte header, then the payload).
#pragma once
#include "npu_g4.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct { const uint8_t *dgc; size_t ndgc; uint64_t ext_va[G4_MAX_SEG]; int n_ext; char name[64]; } g4_tfl_prog;

// programs of the tflite at TFL (N bytes); BASE_VA is where TFL sits in the TPU's address space. Returns the count, -1 on
// a tflite that is not a compiled one.
int g4_tfl_programs(const void *tfl, size_t n, uint64_t base_va, g4_tfl_prog *p, int maxp);
size_t g4_tfl_size(const void *tfl, size_t max);   // bytes the tflite and its buffers span (0: not a tflite)

typedef struct { int rank, shape[8], type; const void *data; size_t size; const float *scale; int nscale; char name[96]; } g4_tfl_tensor;
// the first constant tensor of subgraph SG with TYPE (tflite TensorType, e.g. 9 = INT8) and RANK; 0 if found
int g4_tfl_find_const(const void *tfl, size_t n, int sg, int type, int rank, g4_tfl_tensor *t);
#ifdef __cplusplus
}
#endif
