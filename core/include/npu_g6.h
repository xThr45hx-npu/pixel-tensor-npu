// npu_g6.h — libnpu_g6: C ABI over the G6 NPU. Two transports, picked by g6_open: direct (DarwinnApi2 in
// /vendor/lib64/libedgetpu_util.so; root or device access) or Tachyon (Google's Tachyon compute service through the public
// libedgetpu_litert.so: a plain app uid, SELinux enforcing; ~0.5 ms more per call). G6_TRANSPORT=direct|tachyon forces one;
// unset = direct, then Tachyon if the device cannot be opened. Tachyon needs /system/lib64 before /vendor/lib64 in LD_LIBRARY_PATH.
// Programs = beta-SDK split dirs (desc.bin + p0/p1/p2.bin, see santafe/split_program.py), the same for both transports.
// Direct transport also loads a monolithic dir (program.dgc0 only: SDK 2.3 plugin route, weights inline; g6_bind's p1 is ignored).
#pragma once
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct g6_dev g6_dev;
typedef struct g6_prog g6_prog;
typedef struct { void *host, *dev; size_t size; int fd; int npu_out; } g6_buf;   // npu_out: used as an NPU output (G6_GUARD)
// G6_GUARD=1: once a buffer is an NPU output its host mapping turns read-only; a CPU write faults and is reported (buffer, size),
// then abort. CPU writes into a buffer the NPU also writes leave dirty cache lines that later land on NPU results (qwen_gen
// 2026-12-19: run-to-run differences). Also aborts on g6_flush of such a buffer. G6_GUARD=2: report only (flush check). Unset: off.
g6_dev *g6_open(int power_state);                       // device + TPU/memory wake lock held (direct); Tachyon: service context
int g6_transport(g6_dev *d);                            // 0 = direct, 1 = Tachyon
g6_buf *g6_alloc(g6_dev *d, size_t size);               // dma-heap "system" buffer, imported + mapped to the NPU
g6_buf *g6_alloc_wc(g6_dev *d, size_t size);            // same for a buffer the host only writes (never reads): uncached with Tachyon
int g6_flush(g6_buf *b);                                // host writes -> device
int g6_invalidate(g6_buf *b);                           // device writes -> host
g6_prog *g6_load(g6_dev *d, const char *dir);           // desc + every pK.bin (up to 32) except p1 imported once, shared by bound graphs
void *g6_bind(g6_dev *d, g6_prog *p, const char *p1);   // register a graph for one weight blob (p1); NULL = dir/p1.bin
void *g6_bind_buf(g6_dev *d, g6_prog *p, g6_buf *p1);   // same, with a caller-owned p1 buffer (contents can be rewritten later)
void *g6_bind_scratch(g6_dev *d, g6_prog *p, g6_buf *scratch);   // register with a caller-owned scratch (intermediate) buffer:
                                                        // graphs that never run at the same time can share one (direct only)
size_t g6_in_size(void *graph, int i);
size_t g6_out_size(void *graph, int i);
int g6_num_outputs(void *graph);                        // probes indices until GetOutputTensor fails
void *g6_submit(g6_dev *d, void *graph, g6_buf **in, int nin, g6_buf **out, int nout);   // non-blocking; NULL on error
                                                       // Queued runs keep their order, also when one reads what an earlier one writes. With Tachyon
                                                       // submit first waits for such an earlier run (the service would start both); independent runs overlap.
int g6_chain_begin(g6_dev *d);                           // optional, for programs that run one after the other: the submits up to g6_chain_end go out together
int g6_chain_end(g6_dev *d);                             // 0 = all of them ran (g6_wait on each request as usual). Without root they are ONE graph of the Tachyon service: one round
                                                       // trip instead of one per program. With direct access both do nothing. One thread only. G6_CHAIN=0: off
int g6_wait(void *req);                                 // 0 ok; frees the request (G6_SPIN=1: poll for completion first)
int g6_wait_timing(void *req, double t[3]);             // g6_wait + vendor timing, ms: [submitted->completed, firmware, TPU work]
void *g6_prepare(g6_dev *d, void *graph, g6_buf **in, int nin, g6_buf **out, int nout);   // build a request, not submitted (single-use)
int g6_start(g6_dev *d, void *req);                     // submit a prepared request; 0 ok (then g6_wait)
void g6_discard(void *req);                             // free a prepared request that will not be submitted
double g6_now_ms(void);
g6_buf *g6_import_fd(g6_dev *d, int fd, size_t size, int map_host);   // wrap an existing dma-buf fd (e.g. udmabuf); owns fd
g6_buf *g6_view(g6_dev *d, g6_buf *b, size_t off, size_t size);  // window [off, off+size) of b (dup'd fd, same memory; host = b->host + off). Free with g6_view_free
void g6_view_free(g6_buf *v);
void g6_buf_free(g6_buf *b);                            // Buffer_Free + unmap + close
// g6_set_param: DarwinnApi2_Graph_SetExternalParameter (idx 1 = weights). KEEP AT MOST 14 CALLS OPEN when you change weights this way:
// the driver reads the weights when it starts a call, not when you submit it, and holds calls back from about the 17th open one on.
// Those then run with the weights of a LATER call, without an error (measured on the G6, 2026-12-24: 8, 12, 14 open calls right, 16 and
// 40 wrong). For longer queues bind one graph per weight buffer (g6_bind_buf): 80 open calls were right that way.
int g6_set_param(void *graph, int idx, g6_buf *b);
int g6_unbind(g6_dev *d, void *graph);                  // DarwinnApi2_VirtualDevice_UnregisterGraph
void g6_drop_image(g6_prog *p);                          // monolithic program fully bound: unmap the image (driver has its copy); no more binds
void g6_unload(g6_dev *d, g6_prog *p);                  // free a program and its buffers, after its graphs are unbound
int g6_release_host(g6_dev *d, g6_buf *b);              // weights buffer no longer needed except by graphs bound to it: Tachyon loads
                                                        // their container(s) and frees b's memory (b->host = NULL); direct: no-op
int g6_wake(g6_dev *d, int on);                         // re-acquire (1) / release (0) the wake lock taken by g6_open (G6_WL_TPU/G6_WL_MEM)
// ---- weight packers (npu_g6_pack.c): p1 layouts of the template programs, byte-identical to the compiler
#include <stdint.h>
size_t g6_pack_i8_size(int N, int K, int C);                       // int8 per-channel FC template (C = column chunk: 64 for K=2048, 112 for K=7168)
int g6_pack_i8(void *dst, const int8_t *q, const float *s, int N, int K, int C, float sx);   // sx = template input scale (1/127)
void g6_quant_i8_rows(const float *w, int N, int K, int8_t *q, float *s);                // per-row int8: s = max|w|/127
typedef struct g6_i4map g6_i4map;                                  // int4 FC tile layout (tools/p1_decode_i4.py export, .g6i4)
g6_i4map *g6_i4map_load(const char *path);                         // NULL on error
size_t g6_i4map_p1_size(const g6_i4map *m); int g6_i4map_N(const g6_i4map *m); int g6_i4map_K(const g6_i4map *m);
int g6_pack_i4(void *dst, const g6_i4map *m, const int8_t *q, const float *s);   // q [N][K] in [-8,7] (row-major), s [N] row scales
typedef struct g6_rotmap g6_rotmap;                                // rotated LFM2-MoE expert program layout (kernels/*.g6map)
g6_rotmap *g6_rotmap_load(const char *path);
size_t g6_rotmap_p1_size(const g6_rotmap *r);
const int8_t *g6_rotmap_d1(const g6_rotmap *r);                    // expert-input rotation signs: x' = H2048 (d1 * x) / sqrt(2048)
int g6_pack_rot_expert_q40(void *dst, const g6_rotmap *r, const void *gate, const void *up, const void *down);   // per-channel Q4_0 rows of one expert
#ifdef __cplusplus
}
#endif
