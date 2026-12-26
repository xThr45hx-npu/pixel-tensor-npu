// npu_g4.h — libnpu_g4: fully raw Tensor G4 (rio / Pixel 9) NPU runtime. Zero vendor libraries:
// kernel driver ioctls + firmware VII commands whose descriptors (FlatBuffers) we build ourselves.
// Models = DGC0 v5 (G3/G4 DarwiNN) files from the beta Tensor SDK / CCf, with or without the 33/34-byte cache wrapper.
// The vendor driver needs root, and one process should own the NPU at a time. Without root the library uses Google's Tachyon compute
// service instead (stock Android lets every app and the adb shell use it): same API, same results, except g4_load_view.
// Needs LD_LIBRARY_PATH=/system/lib64:/vendor/lib64 (in that order): g4_main_env sets it. See src/npu_g4_tachyon.inc.
#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

#define G4_MAX_IO 64
#define G4_MAX_SEG 1024

typedef struct g4_dev g4_dev;
typedef struct g4_model g4_model;
typedef struct { void *host; size_t size, len; uint64_t va; int fd;   // size = requested, len = mapped (4K-rounded)
                 const struct g4_transport *tr; } g4_buf;               // fd: dma-buf (vendor driver) or GEM handle (accel)

// ---- device
// Uses the mainline DRM accel driver (the edgetpu node in /dev/accel) if there is one, else the vendor's /dev/edgetpu.
// With the accel driver buffers are GEM objects the CPU and NPU see alike: g4_flush / g4_invalidate do nothing.
// Android without root: call it first in main(). Google's client library is only visible to processes started with
// LD_LIBRARY_PATH=/system/lib64:/vendor/lib64, so this restarts the program with it (once, and only if the device node cannot be opened).
void g4_main_env(char **argv);
int g4_no_root(const g4_dev *d);              // 1: this client goes through the service (its second and later clients are helper processes)
g4_dev *g4_open(void);                         // client + cluster scratch + wake lock (VII seq 0..2)
void g4_close(g4_dev *d);
// Speed: runs get the top NPU and memory clock, which go down again after G4_IDLE_MS (500) without one. Slower and cooler: G4_PSTATE=3.
// For benchmarks: the average NPU clock between the two calls as text, e.g. "NPU at 1119 of 1119 MHz". Print it next to every speed.
void g4_clock_start(void);
const char *g4_clock_stop(void);
int g4_clock_mhz(void);                        // the clock right now; 0: NPU off, -1: not readable (stock Android without root)
uint32_t g4_fw_version(g4_dev *d, int i);      // _IOR 0x1b words (G4 2026-11: 1 0 2 3); 0 with the accel driver

// ---- buffers (dma-heap "system", mapped to the NPU)
g4_buf *g4_alloc(g4_dev *d, size_t size);      // I/O buffer (MAP flags 0xc)
g4_buf *g4_alloc_uncached(g4_dev *d, size_t size);   // I/O buffer, uncached heap: CPU-written data, no flush needed
void g4_buf_free(g4_dev *d, g4_buf *b);
int g4_view(g4_dev *d, const g4_buf *b, size_t off, size_t len, g4_buf *v);   // *v = bytes [off, off + len) of b for a run (not for g4_buf_free). 0 ok. Runs that
                                                     // write one view and read another that overlaps it are not kept in order without root
void g4_flush(g4_buf *b);                      // CPU writes -> device  (DMA_BUF_SYNC END|WRITE after a START)
void g4_flush_range(g4_buf *b, size_t off, size_t len);   // g4_flush for [off, off + len) only (cache lines, no syscall)
void g4_invalidate(g4_buf *b);                 // device writes -> CPU  (DMA_BUF_SYNC START|READ)

// ---- models
typedef struct { char name[64]; uint32_t size; uint32_t layer_off; } g4_tensor;
typedef struct { uint32_t index; uint64_t off, size; int scratch, external; char name[64]; } g4_seg;
                                                 // external: storage-5 data kept outside the DGC0 (g4_parse_ext)   // file segment (inst/params, storage 5)
                                                 // or runtime scratch (storage 3: allocated + mapped by the loader)
typedef struct {
  size_t wrapper;                 // bytes of cache wrapper before the DGC0 FlatBuffer (stripped on load)
  uint32_t version;               // outer DGC0 root field 3 (1 = blobs inside DWS0, 5 = external segments)
  uint64_t exec_off, exec_size;   // DWS0 executable (relative to the stripped DGC0)
  uint32_t cluster;               // executable field 24 (default 0)
  char exec_name[96];
  int nin, nout, nseg;
  int steps;                      // NPU programs inside. More than one: runs only through Google's service (without root, or G4_TRANSPORT=tachyon)
  g4_tensor in[G4_MAX_IO], out[G4_MAX_IO];
  g4_seg seg[G4_MAX_SEG];
} g4_info;
int g4_parse(const void *dgc, size_t n, g4_info *info, char *err, size_t errlen);   // 0 ok
// As g4_parse, for a DGC0 descriptor whose storage-5 segments live elsewhere (compiled tflite: one const input tensor
// each, in segment order): those segments are marked external instead of failing the parse.
int g4_parse_ext(const void *dgc, size_t n, g4_info *info, char *err, size_t errlen);

g4_model *g4_load(g4_dev *d, const void *dgc, size_t n);    // parse, map, VII LOAD (type 3) -> graph token
g4_model *g4_load_file(g4_dev *d, const char *path);
// Load a descriptor parsed with g4_parse_ext: ext_va[k] is the TPU address of the k-th external segment's data, which the
// caller keeps mapped (one buffer can serve several models, e.g. weights shared by prefill and decode).
g4_model *g4_load_ext(g4_dev *d, const void *dgc, size_t n, const uint64_t *ext_va, int n_ext);
g4_buf *g4_alloc_param(g4_dev *d, size_t size);               // params buffer mapped like program memory
void g4_params_done(g4_dev *d, g4_buf *b);                    // no more g4_load_ext from b: without root, frees this process's copy (else a no-op)
g4_model *g4_load_view(g4_dev *d, const g4_model *base, const g4_buf *params);   // share base's program, params from `params`
                                                             // (one VII load, no copy); unload with g4_unload
const g4_info *g4_model_info(const g4_model *m);
uint64_t g4_model_token(const g4_model *m);
void g4_unload(g4_dev *d, g4_model *m);                     // firmware unload (VII type 4) + unmap our buffers

int g4_run(g4_dev *d, g4_model *m, g4_buf **in, g4_buf **out);   // VII EXEC (type 1) + wait; 0 ok
// async: queue commands without waiting (the firmware runs them in order). Returns seq (>= 0) or -1.
int64_t g4_submit_run(g4_dev *d, g4_model *m, g4_buf **in, g4_buf **out);
int64_t g4_submit_load_view(g4_dev *d, const g4_model *base, const g4_buf *params, g4_model **out);   // then g4_finish_load
int g4_finish_load(g4_dev *d, g4_model *m, int64_t seq);   // wait for the load, set the view's graph token
int64_t g4_submit_unload(g4_dev *d, g4_model *m);          // views only; frees m immediately
int g4_wait(g4_dev *d, int64_t seq);                       // 0 ok (sets last retval)
int g4_wait_all(g4_dev *d);
long g4_busy_count(const g4_dev *d);                      // submissions that found the firmware queue full
uint64_t g4_last_retval(const g4_dev *d);
const char *g4_last_error(const g4_dev *d);
double g4_now_ms(void);

// ---- descriptor builders (exposed for tests; return FlatBuffer length, 0 on overflow; out is filled from offset 0)
typedef struct { uint64_t va, size; } g4_iova;
typedef struct { uint32_t index; uint64_t va, size; } g4_segva;
size_t g4_desc_scratch(uint8_t *out, size_t cap, uint64_t va, uint64_t size);
size_t g4_desc_wake(uint8_t *out, size_t cap);
size_t g4_desc_load(uint8_t *out, size_t cap, uint64_t exec_va, uint64_t exec_size, const g4_segva *seg, int nseg);
size_t g4_desc_unload(uint8_t *out, size_t cap, uint64_t token);
size_t g4_desc_exec(uint8_t *out, size_t cap, uint64_t token, const g4_iova *in, int nin, const g4_iova *out_io, int nout);

#ifdef __cplusplus
}
#endif
