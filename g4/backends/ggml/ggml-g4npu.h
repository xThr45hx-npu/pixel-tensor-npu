// ggml-g4npu — Google Tensor G4 NPU backend (libnpu_g4, raw kernel driver ioctls). See ggml-g4npu.cpp.
#pragma once
#include "ggml-backend.h"
#ifdef __cplusplus
extern "C" {
#endif
GGML_BACKEND_API ggml_backend_reg_t ggml_backend_g4npu_reg(void);
GGML_BACKEND_API void ggml_backend_g4npu_stats(double * pack_ms, long * npu_calls);
#ifdef __cplusplus
}
#endif
