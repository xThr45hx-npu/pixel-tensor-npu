// The engine only unpacks zstd files for the LFM2.5-24B experiments (LFM_X2DIR). The app runs the 8B, which has none:
// this stands in for libzstd, and reports a failure if it is ever called.
#pragma once
#include <stddef.h>
static inline size_t ZSTD_decompress(void *dst, size_t cap, const void *src, size_t n) { (void)dst; (void)cap; (void)src; (void)n; return 0; }
