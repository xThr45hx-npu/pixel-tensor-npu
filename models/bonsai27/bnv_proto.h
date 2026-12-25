// bnv_proto.h — first bytes bnv_enc writes to its caller
#pragma once
#include <stdint.h>
typedef struct { char magic[4]; int32_t n, nx, ny, npos, dim; float ms_decode, ms_load, ms_encode, rms; char msg[160]; } BnvHead;   // "BNV1": n rows of dim floats follow (row i = column i % nx, line i / nx; the picture takes npos positions). "BNVE": msg = what went wrong
