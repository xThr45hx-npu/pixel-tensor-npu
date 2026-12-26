// g4_matmul — any weight matrix on the Tensor G3/G4 NPU without a compiler: its values are poured into ready programs of fixed sizes
// (the public set https://huggingface.co/xThr45hx/Tensor_G4-NPU-kernels, folder g4npu_kernels16).
#pragma once
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct g4mm g4mm;
// y = W x for rows of x, W [n][k] by rows. passes 1: 4 bit per weight; 2: a second program carries what 4 bit leaves over, together about 8 bit, twice the NPU time.
// NULL: g4p_error() (g4_program.h). kernels: the folder with manifest.txt
g4mm *g4mm_new(const char *kernels, const float *w, int n, int k, int passes);
int g4mm_run(g4mm *m, const float *x, int rows, float *y);   // x [rows][k], y [rows][n]. 0 ok
void g4mm_free(g4mm *m);
int g4mm_fits(const char *kernels, int n, int k);            // programs per pass this matrix takes, 0: no kernels there
#ifdef __cplusplus
}
#endif
