// bonsai_npu — Bonsai-27B (qwen35, Q1_0_g128) text decode on the Tensor G6 NPU.
//   NPU (DarwinnApi2, 1-bit weights + fp16 scales, Huffman-compressed, 1.17 bits/weight):
//     per layer  L<nn>_in  : rmsnorm(attn_norm) + fused input projections
//                L<nn>_mlp : out-proj + residual + rmsnorm(post_attention_norm) + SwiGLU MLP + residual
//     head0..3             : rmsnorm(output_norm) + LM head (vocab rows j*65536 ..)
//   CPU: token embedding (Q1_0 row), DeltaNet conv/gated delta rule/gated norm, attention (q/k norm, rope, KV cache, GQA).
//   llama.cpp (vocab only): tokenizer / detokenizer.
// usage: bonsai_npu <gguf> <model_dir> [-p prompt] [-n n] [-c ctx] [--ctk f32|f16|turbo3|turbo2] [--ctv ..] [-f prompt_file] [--chat] [--think] [--temp t] [--top-k k] [--seed s]
//                   [--dump-logits f] [--tokens "id id ..."] [--pb 4|1] [--no-pipe] [--spec N] [-t threads] [--cool]   (run as root: NPU device)
//   --pb 4 (default): prompt in 4-token chunks through T=4 programs (L<nn>_*/t4_p0.bin + t4_*/), which share the decode p1 buffers;
//                     two chunks pipelined CPU/NPU (--no-pipe: one chunk at a time)
//   --spec N (default 3, 0 = off): speculative decode, prompt-lookup drafts of up to N tokens verified in one T=4 pass (T=4 LM head
//                     head<j>/t4_*.bin on the same p1); DeltaNet writes copy-on-write state, partial accepts redo the rows on the CPU
//   --dspark f / --no-dspark / --dspark-window N: PrismML DSpark drafter (default <gguf dir>/Bonsai-27B-dspark-Q4_1.gguf, window 512;
//                     dspark.c: trunk on the CPU, LM head shared with the target on the NPU); without it, prompt-lookup drafts
//   env: BN_SPIN=1 (old spin-wait CPU defaults; default = KMP_BLOCKTIME=0, BN_DMA_LAT=100, BN_UCLAMP_DECODE=1024), BN_AB=0 (T=4 alpha/beta on the CPU instead of dn/t4c), BN_AB_CHECK=1,
//        BN_DMA_LAT=<us> (PM QoS, e.g. 100 with KMP_BLOCKTIME=0: sleep in WFI), BN_DS_DEBUG=1 (per-round drafts vs target picks), BN_UCLAMP / BN_UCLAMP_DECODE (per-thread uclamp.min for prefill / decode, default 1024 / 0), BN_DUMP4=1 (+ --dump-logits: every prompt position via the T=4 heads),
//        BN_SELFTEST=1 / BN_BENCH4=<ctx> / BN_ATTN_BENCH=<n> (CPU-only tests)
#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <linux/dma-heap.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <omp.h>
#include <arm_neon.h>
#include <sched.h>
#include <pthread.h>
#include <signal.h>
#include <sys/syscall.h>
#include "gguf.h"
#include "llama.h"
#include "dspark.h"

// ---------------- model constants (qwen35 / Bonsai-27B; checked against the GGUF at load) ----------------
enum { D = 5120, NL = 64, KH = 16, VH = 48, HD = 128, NCONV = 10240, ZOFF = 10240, AOFF = 16384, BOFF = 16432, NY_LIN = 16480,
       QH = 24, KVH = 4, AHD = 256, NY_ATT = 14336, NO = 6144, NROT = 64, NHEAD_PROG = 4, HEAD_ROWS = 65536 };
static const float EPS = 1e-6f, ROPE_BASE = 1e7f;
static int is_attn(int il) { return il % 4 == 3; }

// ---------------- DarwinnApi2 ----------------
typedef struct { uint64_t code; const char *msg; } St;
#define API(ret, name, args) typedef ret (*t_##name) args; static t_##name name;
API(St, GetDefaultDeviceSpec, (int *, uint8_t *, int *, int *, const char **, int *))
API(St, CreateVirtualDevice, (int, uint8_t, int, int, const char *, int, void **))
API(void *, EdgeTpuDevice_GetVirtualDevice, (void *))
API(void *, VirtualDevice_GetBufferFactory, (void *))
API(St, VirtualDevice_RegisterGraphWithExternalParameter, (void *, const void *, size_t, int, int, int, int, void **, size_t, void **))
API(St, Graph_GetInputTensor, (void *, int, void **))
API(St, Graph_GetOutputTensor, (void *, int, void **))
API(St, Graph_SetExternalParameter, (void *, int, void *))
API(size_t, TensorInfo_SizeBytes, (void *))
API(void *, AllocateMemoryOptions2, (int, int, int, int))
API(St, BufferFactory_ImportBufferByFd, (void *, void *, int, int, size_t, size_t, void **))
API(St, Buffer_MapToDevice, (void *))
API(St, Buffer_FlushCache, (void *))
API(St, Buffer_InvalidateCache, (void *))
API(St, VirtualDevice_CreateInferenceRequest, (void *, void *, void **))
API(St, InferenceRequest_AddInput, (void *, int, void *))
API(St, InferenceRequest_AddOutput, (void *, int, void *))
API(St, InferenceRequest_SetPowerState, (void *, int))
API(St, InferenceRequest_SetMemoryPowerState, (void *, int))
API(St, VirtualDevice_Submit, (void *, void *))
API(St, Request_Wait, (void *))
API(void, Request_Free, (void *))
API(St, VirtualDevice_CreateTpuAndMemoryWakeLock, (void *, int, int, void **))
API(St, VirtualDevice_CreateAcquireWakeLockRequest, (void *, void *, void **))
API(St, VirtualDevice_CreateReleaseWakeLockRequest, (void *, void *, void **))
#define OK(call, what) do { St _s = (call); if (_s.code) { fprintf(stderr, "[npu] %s failed: %llu %s\n", what, \
  (unsigned long long)_s.code, _s.msg ? _s.msg : ""); exit(2); } } while (0)

static void *g_vdev, *g_fac, *g_mem; static size_t g_dma; static double g_npu_ms, g_wait_ms; static int g_calls; static __thread int t_worker;
static double now_ms(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
static double proc_cpu_ms(void) { struct timespec t; clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }   // all threads (incl. OpenMP spin-wait)

typedef struct { void *buf; float *host; size_t n; int fd; } Buf;
static Buf buf_new(size_t n, const void *init) {
  Buf b = { 0 }; b.n = n;
  int h = open("/dev/dma_heap/system", O_RDWR | O_CLOEXEC);
  struct dma_heap_allocation_data d = { .len = (n + 4095) & ~(size_t)4095, .fd_flags = O_RDWR | O_CLOEXEC };
  if (h < 0 || ioctl(h, DMA_HEAP_IOCTL_ALLOC, &d) < 0) { fprintf(stderr, "dma alloc %zu failed at %.0f MB\n", n, g_dma / 1e6); exit(3); }
  close(h); b.host = mmap(NULL, d.len, PROT_READ | PROT_WRITE, MAP_SHARED, d.fd, 0); g_dma += d.len;
  if (init) memcpy(b.host, init, n); else memset(b.host, 0, n);
  OK(BufferFactory_ImportBufferByFd(g_fac, g_mem, 0, d.fd, n, 0, &b.buf), "ImportBufferByFd");
  OK(Buffer_MapToDevice(b.buf), "MapToDevice"); OK(Buffer_FlushCache(b.buf), "FlushCache"); b.fd = d.fd;
  return b;
}
static Buf buf_view(const Buf *a, size_t n) {                   // the first n bytes of a, as its own device buffer (same memory)
  Buf b = *a; b.n = n; OK(BufferFactory_ImportBufferByFd(g_fac, g_mem, 0, a->fd, n, 0, &b.buf), "ImportBufferByFd view");
  OK(Buffer_MapToDevice(b.buf), "MapToDevice view"); return b;
}
static void *read_all(const char *p, size_t *n) {
  FILE *f = fopen(p, "rb"); if (!f) return NULL; fseek(f, 0, SEEK_END); const long l = ftell(f); fseek(f, 0, SEEK_SET); if (l < 0) { fclose(f); return NULL; }
  *n = (size_t)l; void *b = malloc(*n ? *n : 1); if (b && fread(b, 1, *n, f) != *n) { free(b); b = NULL; } fclose(f); return b;
}
// prog_load(dir): desc.bin + p0/p1/p2.bin in dir. *p1 out = the p1 buffer. prog_load_shared: desc/p2 from base, p0 from a file,
// p1 = an already registered buffer (the T=4 programs read the decode program's p1: same layout, checked byte-for-byte at build).
static void *prog_reg(const char *what, const char *descp, const char *p0p, const char *p1p, const char *p2p, void *p1buf, void **p1out, size_t *p1n) {
  size_t nd, n; void *bp[3], *graph = NULL; void *desc = read_all(descp, &nd);
  if (!desc) { fprintf(stderr, "missing %s\n", descp); exit(1); }
  const char *ps[3] = { p0p, p1p, p2p }; int np = 3;
  for (int j = 0; j < 3; ++j) {
    if (j == 1 && p1buf) { bp[1] = p1buf; continue; }
    void *d = read_all(ps[j], &n);
    if (!d && j == 2) { np = 2; break; }                         // some programs have only p0/p1
    if (!d) { fprintf(stderr, "missing %s\n", ps[j]); exit(1); }
    Buf b = buf_new(n, d); bp[j] = b.buf; free(d); if (j == 1 && p1n) *p1n = n;
  }
  OK(VirtualDevice_RegisterGraphWithExternalParameter(g_vdev, desc, nd, 0, 0, 1, 0, bp, np, &graph), what);
  free(desc); if (p1out) *p1out = bp[1]; return graph;
}
static void *prog_load(const char *dir, size_t *p1n, void **p1out) {
  char p[4][1024]; snprintf(p[0], 1024, "%s/desc.bin", dir);
  for (int j = 0; j < 3; ++j) snprintf(p[j + 1], 1024, "%s/p%d.bin", dir, j);
  return prog_reg(dir, p[0], p[1], p[2], p[3], NULL, p1out, p1n);
}
static void *prog_load_shared(const char *base, const char *p0, void *p1buf) {
  char d[1024], p2[1024]; snprintf(d, sizeof d, "%s/desc.bin", base); snprintf(p2, sizeof p2, "%s/p2.bin", base);
  return prog_reg(p0, d, p0, NULL, p2, p1buf, NULL, NULL);
}
static int file_exists(const char *p) { struct stat st; return stat(p, &st) == 0; }
// Queue (BN_Q, default 1 with the NPU DeltaNet programs): requests of one client run in order, so layers can be submitted back to back
// and chained through device buffers. Drain points: INV() = the CPU reads an NPU result.
static int g_ps = 7;                                           // BN_PS: 6 = 1114, 7 = 1190, 24 = 1286 MHz (+~20 % TPU power)
static int g_q, g_nrq; static void *g_rq[256]; static double g_sub_ms;
static void q_drain(void) {
  if (!g_nrq) return;
  double t = now_ms(); for (int i = 0; i < g_nrq; ++i) { OK(Request_Wait(g_rq[i]), "Wait (queued)"); Request_Free(g_rq[i]); }
  g_nrq = 0; t = now_ms() - t; g_npu_ms += t; g_wait_ms += t;
}
#define INV(b, what) do { q_drain(); OK(Buffer_InvalidateCache(b), what); } while (0)
static int q_push(void *req, double t) {   // 1 = queued
  if (!g_q || t_worker) return 0;
  g_rq[g_nrq++] = req; g_calls++; g_sub_ms += now_ms() - t; if (g_nrq == 256) q_drain(); return 1;
}
static void npu_run(void *graph, Buf **in, int nin, Buf *out) {
  double t = now_ms(); void *req = NULL;
  OK(VirtualDevice_CreateInferenceRequest(g_vdev, graph, &req), "CreateInferenceRequest");
  OK(InferenceRequest_SetPowerState(req, g_ps), "SetPowerState");
  OK(InferenceRequest_SetMemoryPowerState(req, 6), "SetMemoryPowerState");
  for (int i = 0; i < nin; ++i) OK(InferenceRequest_AddInput(req, i, in[i]->buf), "AddInput");
  OK(InferenceRequest_AddOutput(req, 0, out->buf), "AddOutput");
  OK(VirtualDevice_Submit(g_vdev, req), "Submit"); if (q_push(req, t)) return; OK(Request_Wait(req), "Wait"); Request_Free(req);
  double dt = now_ms() - t; g_npu_ms += dt; g_calls++; if (!t_worker) g_wait_ms += dt;   // wait = host blocked on the NPU
}
static void npu_run_io(void *graph, Buf **in, int nin, Buf **out, int nout) {
  double t = now_ms(); void *req = NULL;
  OK(VirtualDevice_CreateInferenceRequest(g_vdev, graph, &req), "CreateInferenceRequest");
  OK(InferenceRequest_SetPowerState(req, g_ps), "SetPowerState"); OK(InferenceRequest_SetMemoryPowerState(req, 6), "SetMemoryPowerState");
  for (int i = 0; i < nin; ++i) OK(InferenceRequest_AddInput(req, i, in[i]->buf), "AddInput");
  for (int i = 0; i < nout; ++i) OK(InferenceRequest_AddOutput(req, i, out[i]->buf), "AddOutput");
  OK(VirtualDevice_Submit(g_vdev, req), "Submit"); if (q_push(req, t)) return; OK(Request_Wait(req), "Wait"); Request_Free(req);
  double dt = now_ms() - t; g_npu_ms += dt; g_calls++; if (!t_worker) g_wait_ms += dt;
}
static void *g_wl; static int g_awake;
static void npu_wake(int on) {                                   // hold (1) / release (0) the NPU and memory power lock; every submitted program has to be done before a release
  if (!g_wl || on == g_awake) return; void *r = NULL; if (!on) q_drain();
  OK(on ? VirtualDevice_CreateAcquireWakeLockRequest(g_vdev, g_wl, &r) : VirtualDevice_CreateReleaseWakeLockRequest(g_vdev, g_wl, &r), "wake request"); OK(VirtualDevice_Submit(g_vdev, r), "wake submit"); OK(Request_Wait(r), "wake wait"); Request_Free(r); g_awake = on;
  if (getenv("BN_WAKE_LOG")) fprintf(stderr, "[bonsai_npu] NPU power lock %s\n", on ? "held" : "released");
}
static void npu_init(void) {
  void *L = dlopen("/vendor/lib64/libedgetpu_util.so", RTLD_NOW | RTLD_LOCAL);
  if (!L) { fprintf(stderr, "dlopen libedgetpu_util: %s\n", dlerror()); exit(1); }
#define LOAD(name) name = (t_##name)dlsym(L, "DarwinnApi2_" #name); if (!name) name = (t_##name)dlsym(L, "DarwinnDelegate_" #name); \
  if (!name) { fprintf(stderr, "missing %s\n", #name); exit(1); }
  LOAD(GetDefaultDeviceSpec) LOAD(CreateVirtualDevice) LOAD(EdgeTpuDevice_GetVirtualDevice) LOAD(VirtualDevice_GetBufferFactory)
  LOAD(VirtualDevice_RegisterGraphWithExternalParameter) LOAD(Graph_GetInputTensor) LOAD(Graph_GetOutputTensor) LOAD(Graph_SetExternalParameter)
  LOAD(TensorInfo_SizeBytes) LOAD(AllocateMemoryOptions2) LOAD(BufferFactory_ImportBufferByFd) LOAD(Buffer_MapToDevice)
  LOAD(Buffer_FlushCache) LOAD(Buffer_InvalidateCache) LOAD(VirtualDevice_CreateInferenceRequest) LOAD(InferenceRequest_AddInput)
  LOAD(InferenceRequest_AddOutput) LOAD(InferenceRequest_SetPowerState) LOAD(InferenceRequest_SetMemoryPowerState)
  LOAD(VirtualDevice_Submit) LOAD(Request_Wait) LOAD(Request_Free) LOAD(VirtualDevice_CreateTpuAndMemoryWakeLock)
  LOAD(VirtualDevice_CreateAcquireWakeLockRequest) LOAD(VirtualDevice_CreateReleaseWakeLockRequest)
  if (getenv("BN_PS")) g_ps = atoi(getenv("BN_PS"));
  int fam = 0, dt = 0, cnt = 0, fl = 0; uint8_t ht = 0; const char *sp = NULL; void *edev = NULL, *wl = NULL, *wr = NULL;
  OK(GetDefaultDeviceSpec(&fam, &ht, &dt, &cnt, &sp, &fl), "GetDefaultDeviceSpec");
  OK(CreateVirtualDevice(fam, ht, dt, cnt, sp, fl, &edev), "CreateVirtualDevice");
  g_vdev = EdgeTpuDevice_GetVirtualDevice(edev); g_fac = VirtualDevice_GetBufferFactory(g_vdev);
  OK(VirtualDevice_CreateTpuAndMemoryWakeLock(g_vdev, 6, 6, &wl), "WakeLock");
  OK(VirtualDevice_CreateAcquireWakeLockRequest(g_vdev, wl, &wr), "AcquireReq");
  OK(VirtualDevice_Submit(g_vdev, wr), "AcquireSubmit"); OK(Request_Wait(wr), "AcquireWait"); Request_Free(wr); g_wl = wl; g_awake = 1;
  g_mem = AllocateMemoryOptions2(0, 1, 1, 0);
}

// ---------------- GGUF (CPU-side tensors, mmap) ----------------
static struct gguf_context *g_gg; static uint8_t *g_map; static size_t g_data_off;
static const void *gt(const char *name, int type) {
  int64_t id = gguf_find_tensor(g_gg, name);
  if (id < 0) { fprintf(stderr, "tensor %s not in GGUF\n", name); exit(1); }
  if (type >= 0 && (int)gguf_get_tensor_type(g_gg, id) != type) { fprintf(stderr, "tensor %s: type %d, want %d\n", name, (int)gguf_get_tensor_type(g_gg, id), type); exit(1); }
  return g_map + g_data_off + gguf_get_tensor_offset(g_gg, id);
}
static float h2f(uint16_t h) {
  uint32_t s = (h & 0x8000u) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff, f;
  if (e == 0) { if (!m) f = s; else { e = 127 - 15 + 1; while (!(m & 0x400)) { m <<= 1; e--; } f = s | (e << 23) | ((m & 0x3ff) << 13); } }
  else if (e == 31) f = s | 0x7f800000u | (m << 13); else f = s | ((e + 112) << 23) | (m << 13);
  float r; memcpy(&r, &f, 4); return r;
}
static void embed_row(int tok, float *x) {                       // Q1_0: per 128 values {fp16 d, 16 B sign bits LSB-first}, bit 1 = +d
  const uint8_t *row = (const uint8_t *)gt("token_embd.weight", 41) + (size_t)tok * (D / 128) * 18;
  for (int g = 0; g < D / 128; ++g) {
    const uint8_t *b = row + g * 18; float d = h2f((uint16_t)(b[0] | (b[1] << 8)));
    for (int i = 0; i < 128; ++i) x[g * 128 + i] = ((b[2 + i / 8] >> (i % 8)) & 1) ? d : -d;
  }
}

#include "pics.inc"
// ---------------- per-layer CPU state ----------------
typedef struct { const float *conv, *a, *dt, *norm, *anorm; const uint8_t *wa, *wb; float *cst, *S, *cstn, *Sn; } Lin;   // cstn/Sn: speculative copies (verify writes them; commit swaps)   // conv [NCONV][4], a/dt [VH], norm [HD]; anorm/wa/wb (attn_norm, Q1_0 ssm_alpha/beta) for batched rows; state
typedef struct { const float *qn, *kn; uint8_t *K, *V; } Att;              // K/V [KVH][ctx][row], row format per --ctk/--ctv
static Att g_att[NL]; static int g_ctx = 262144;      // model context_length; KV pages are touched lazily

// ---------------- KV cache formats ----------------
// f32 / f16 / turbo3 (TurboQuant 3-bit, llama-turbo ggml-turbo-quant.c: per 128-group L2 norm, WHT rotation, 8 Lloyd-Max
// centroids; 50 B per 128 values = 3.125 bits). turbo3 rows live in the rotated space: q gets the forward WHT so the scores are
// dot products there, V is accumulated rotated and gets the inverse WHT once per head.
enum { KV_F32, KV_F16, KV_T3, KV_T2 };   // turbo2: same scheme, 4 centroids, 34 B per 128 values = 2.125 bits
static int g_ctk = KV_T2, g_ctv = KV_T3;   // default K turbo2 + V turbo3: on Bonsai-27B V carries the error (teacher-forced KL 0.003 vs 0.007 for V turbo2)
static const char *kv_name(int t) { return t == KV_F32 ? "f32" : t == KV_F16 ? "f16" : t == KV_T3 ? "turbo3" : "turbo2"; }
static int is_turbo(int t) { return t >= KV_T3; }
static int kv_parse(const char *s) { return !strcmp(s, "f32") ? KV_F32 : !strcmp(s, "f16") ? KV_F16 : !strcmp(s, "turbo3") ? KV_T3 : !strcmp(s, "turbo2") ? KV_T2 : -1; }
static size_t kv_row(int t) { return t == KV_F32 ? AHD * 4 : t == KV_F16 ? AHD * 2 : t == KV_T3 ? (AHD / 128) * 50 : (AHD / 128) * 34; }
void quantize_row_turbo3_0_ref(const float *x, void *y, int64_t k);
void quantize_row_turbo2_0_ref(const float *x, void *y, int64_t k);
void turbo3_0_dot_f32_rows(const void *x, int64_t k, const float *const *y, int nr, float *out);
void turbo3_0_axpy_f32_rows(const void *x, int64_t k, float *const *y, const float *w, int nr);
void turbo_cpu_fwht_inverse(float *x, int group_size);
extern int turbo3_cpu_wht_group_size;
static float g_t2lut[256][4];                                   // turbo2: one byte = 4 indices -> 4 centroids
static float g_wht[128][128];                                    // row i = inverse WHT of e_i; the WHT is orthonormal, so the
static void wht_init(void) {                                     // forward transform is (F x)_i = <row i, x>
  turbo3_cpu_wht_group_size = 128;
  static const float C2[4] = { -0.133462f, -0.039994f, 0.039994f, 0.133462f };      // CENTROIDS_2BIT (ggml-turbo-quant.c)
  for (int b = 0; b < 256; ++b) for (int e = 0; e < 4; ++e) g_t2lut[b][e] = C2[(b >> 2 * e) & 3];
  for (int i = 0; i < 128; ++i) { memset(g_wht[i], 0, sizeof g_wht[i]); g_wht[i][i] = 1; turbo_cpu_fwht_inverse(g_wht[i], 128); }
}
static inline float dotv(const float *a, const float *b, int n) {         // n % 16 == 0
  float32x4_t s0 = vdupq_n_f32(0), s1 = s0, s2 = s0, s3 = s0;
  for (int i = 0; i < n; i += 16) {
    s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i)); s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    s2 = vfmaq_f32(s2, vld1q_f32(a + i + 8), vld1q_f32(b + i + 8)); s3 = vfmaq_f32(s3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
  }
  return vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
}
static void wht_fwd(float *x) { float t[128]; for (int i = 0; i < 128; ++i) t[i] = dotv(g_wht[i], x, 128); memcpy(x, t, sizeof t); }
static void kv_store(int t, uint8_t *dst, const float *x) {
  if (t == KV_F32) memcpy(dst, x, AHD * 4);
  else if (t == KV_F16) { for (int i = 0; i < AHD; i += 4) vst1_f16((__fp16 *)dst + i, vcvt_f16_f32(vld1q_f32(x + i))); }
  else if (t == KV_T3) quantize_row_turbo3_0_ref(x, dst, AHD);
  else quantize_row_turbo2_0_ref(x, dst, AHD);
}
enum { GQ = 24 / 4, MAXB = 4, MAXQ = GQ * MAXB };               // q heads per kv head; batched rows (T=4 programs) -> up to 24 queries per kv head
static inline void kv_load8(int t, const uint8_t *row, int i, float32x4_t *a, float32x4_t *b) {
  if (t == KV_F32) { *a = vld1q_f32((const float *)row + i); *b = vld1q_f32((const float *)row + i + 4); }
  else { float16x8_t h = vld1q_f16((const __fp16 *)row + i); *a = vcvt_f32_f16(vget_low_f16(h)); *b = vcvt_high_f32_f16(h); }
}
static inline float silu(float x) { return x / (1.0f + expf(-x)); }
static inline float softplus(float x) { return x > 20.0f ? x : logf(1.0f + expf(x)); }
static inline float dot(const float *a, const float *b, int n) { float s = 0; for (int i = 0; i < n; ++i) s += a[i] * b[i]; return s; }

// DeltaNet for nb consecutive tokens (rows of Y, stride NY_LIN); alpha/beta of token t at ab + t*abs (alpha[VH], then beta[VH]).
// Conv runs token by token per channel; the recurrence runs all nb tokens per head so the head's 64 KB state stays in cache.
// spec = 1: read the committed state (cst, S) and write the speculative copies (cstn, Sn); S is copied on write by the first token.
static FILE *g_dumpy[NL]; static Lin g_lin[NL];                // env BN_DUMPY=<l1,l2,..>:<prefix>: committed inproj rows of DeltaNet layers
static void deltanet_b(Lin *w, const float *Y, int nb, const float *ab, int abs, float *O, int spec) {
  static float qkv[MAXB][NCONV]; float *cs = w->cst; FILE *df = (spec || w < g_lin || w >= g_lin + NL) ? NULL : g_dumpy[w - g_lin];
  if (df)                                                         // (alpha/beta columns = the values actually used)
    for (int t = 0; t < nb; ++t) { float r[NY_LIN]; memcpy(r, Y + (size_t)t * NY_LIN, sizeof r); memcpy(r + AOFF, ab + (size_t)t * abs, 2 * VH * 4); fwrite(r, 4, NY_LIN, df); }
  if (spec) { memcpy(w->cstn, w->cst, NCONV * 3 * 4); cs = w->cstn; }
  for (int c = 0; c < NCONV; ++c) {                              // causal conv1d (3 past + current) + SiLU; state keeps last 3
    float *s = cs + c * 3; const float *k = w->conv + c * 4;
    for (int t = 0; t < nb; ++t) {
      float x = Y[(size_t)t * NY_LIN + c], a = k[0] * s[0] + k[1] * s[1] + k[2] * s[2] + k[3] * x;
      s[0] = s[1]; s[1] = s[2]; s[2] = x; qkv[t][c] = silu(a);
    }
  }
  for (int t = 0; t < nb; ++t)
    for (int h = 0; h < 2 * KH; ++h) { float *p = qkv[t] + h * HD; float r = 1.0f / sqrtf(dot(p, p, HD) + EPS); for (int i = 0; i < HD; ++i) p[i] *= r; }
  const float scale = 1.0f / sqrtf((float)HD);
  #pragma omp parallel for schedule(static)
  for (int h = 0; h < VH; ++h) {
    float *Ms = w->S + (size_t)h * HD * HD, *M = (spec ? w->Sn : w->S) + (size_t)h * HD * HD;
    for (int t = 0; t < nb; ++t) {
      const float *q = qkv[t] + (h % KH) * HD, *k = qkv[t] + KH * HD + (h % KH) * HD, *v = qkv[t] + 2 * KH * HD + h * HD;
      const float *abt = ab + (size_t)t * abs;
      float beta = 1.0f / (1.0f + expf(-abt[VH + h])), decay = expf(softplus(abt[h] + w->dt[h]) * w->a[h]);
      float out[HD], ss = 0, kq = dot(k, q, HD); float32x4_t vd = vdupq_n_f32(decay);
      for (int j = 0; j < HD; ++j) {                             // M[j][i] = S[i][j]; one read pass gives r.k and r.q (old r), then
        const float *r = (t ? M : Ms) + j * HD; float *rw = M + j * HD;   // r = decay*r + dl*k; q.r_new = decay*(r.q) + dl*(k.q)
        float32x4_t a0 = vdupq_n_f32(0), a1 = a0, a2 = a0, a3 = a0, b0 = a0, b1 = a0, b2 = a0, b3 = a0;
        for (int i = 0; i < HD; i += 16) {
          float32x4_t r0 = vld1q_f32(r + i), r1 = vld1q_f32(r + i + 4), r2 = vld1q_f32(r + i + 8), r3 = vld1q_f32(r + i + 12);
          a0 = vfmaq_f32(a0, r0, vld1q_f32(k + i)); a1 = vfmaq_f32(a1, r1, vld1q_f32(k + i + 4));
          a2 = vfmaq_f32(a2, r2, vld1q_f32(k + i + 8)); a3 = vfmaq_f32(a3, r3, vld1q_f32(k + i + 12));
          b0 = vfmaq_f32(b0, r0, vld1q_f32(q + i)); b1 = vfmaq_f32(b1, r1, vld1q_f32(q + i + 4));
          b2 = vfmaq_f32(b2, r2, vld1q_f32(q + i + 8)); b3 = vfmaq_f32(b3, r3, vld1q_f32(q + i + 12));
        }
        float rk = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3))), rq = vaddvq_f32(vaddq_f32(vaddq_f32(b0, b1), vaddq_f32(b2, b3)));
        float dl = (v[j] - decay * rk) * beta; float32x4_t vdl = vdupq_n_f32(dl);
        for (int i = 0; i < HD; i += 4) vst1q_f32(rw + i, vfmaq_f32(vmulq_f32(vld1q_f32(r + i), vd), vdl, vld1q_f32(k + i)));
        out[j] = (decay * rq + dl * kq) * scale; ss += out[j] * out[j];
      }
      float rn = 1.0f / sqrtf(ss / HD + EPS); const float *z = Y + (size_t)t * NY_LIN + ZOFF + h * HD; float *o = O + (size_t)t * NO + h * HD;
      for (int j = 0; j < HD; ++j) o[j] = out[j] * rn * w->norm[j] * silu(z[j]);
    }
  }
}
static void deltanet(Lin *w, const float *y, float *o) { deltanet_b(w, y, 1, y + AOFF, NY_LIN, o, 0); }
// out[t*os + r] = W[r] . x[t] (Q1_0 rows: D/128 blocks of {fp16 d, 16 B sign bits LSB-first, bit 1 = +d}), r < nr, t < nb
static void q1_rows(const uint8_t *W, int nr, const float *x, int nb, float *out, int os) {
  static const uint32_t BIT0[4] = { 1, 2, 4, 8 }, BIT1[4] = { 16, 32, 64, 128 };
  const uint32x4_t b0 = vld1q_u32(BIT0), b1 = vld1q_u32(BIT1), sg = vdupq_n_u32(0x80000000u);
  #pragma omp parallel for schedule(static)
  for (int r = 0; r < nr; ++r) {
    const uint8_t *row = W + (size_t)r * (D / 128) * 18; float32x4_t acc[MAXB];
    for (int t = 0; t < nb; ++t) acc[t] = vdupq_n_f32(0);
    for (int g = 0; g < D / 128; ++g) {
      const uint8_t *bk = row + g * 18; const float d = h2f((uint16_t)(bk[0] | bk[1] << 8)); float32x4_t s[MAXB];
      for (int t = 0; t < nb; ++t) s[t] = vdupq_n_f32(0);
      for (int i = 0; i < 16; ++i) {                             // byte i = values 8i..8i+7; clear bit -> flip the sign of x
        const uint32x4_t bb = vdupq_n_u32(bk[2 + i]), f0 = vbicq_u32(sg, vtstq_u32(bb, b0)), f1 = vbicq_u32(sg, vtstq_u32(bb, b1));
        for (int t = 0; t < nb; ++t) {
          const float *xp = x + (size_t)t * D + g * 128 + i * 8;
          s[t] = vaddq_f32(s[t], vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(vld1q_f32(xp)), f0)));
          s[t] = vaddq_f32(s[t], vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(vld1q_f32(xp + 4)), f1)));
        }
      }
      for (int t = 0; t < nb; ++t) acc[t] = vfmaq_n_f32(acc[t], s[t], d);
    }
    for (int t = 0; t < nb; ++t) out[(size_t)t * os + r] = vaddvq_f32(acc[t]);
  }
}
static void rmsnorm_w(float *x, const float *w, int n) { float r = 1.0f / sqrtf(dot(x, x, n) / n + EPS); for (int i = 0; i < n; ++i) x[i] *= r * w[i]; }
static void rope(float *x, const float *cs, const float *sn) {
  for (int i = 0; i < NROT / 2; ++i) { float a = x[i], b = x[i + NROT / 2]; x[i] = a * cs[i] - b * sn[i]; x[i + NROT / 2] = a * sn[i] + b * cs[i]; }
}
void dequantize_row_turbo3_0(const void *x, float *y, int64_t k);
static void kv_deq(int t, const uint8_t *row, float *out) {     // one cached row -> AHD f32 (turbo: rotated space, centroid * norm)
  if (t == KV_F32) memcpy(out, row, AHD * 4);
  else if (t == KV_F16) { for (int i = 0; i < AHD; i += 8) { float32x4_t a, b; kv_load8(t, row, i, &a, &b); vst1q_f32(out + i, a); vst1q_f32(out + i + 4, b); } }
  else if (t == KV_T3) dequantize_row_turbo3_0(row, out, AHD);
  else for (int b = 0; b < AHD / 128; ++b) {
    const uint8_t *blk = row + b * 34; const float32x4_t nrm = vdupq_n_f32(h2f((uint16_t)(blk[0] | blk[1] << 8)));
    for (int i = 0; i < 32; ++i) vst1q_f32(out + b * 128 + 4 * i, vmulq_f32(vld1q_f32(g_t2lut[blk[2 + i]]), nrm));
  }
}
// Attention for nb consecutive tokens at positions pos0.. (rows of Y, stride NY_ATT; out rows of O, stride NO). Per kv head: its GQ
// q heads for all nb tokens (nq <= MAXQ queries, padded to a multiple of 4). Cached rows are dequantized once per block of RB rows,
// scores = 4 rows x 4 queries register tiles, values = 4 queries x 16 dims tiles; causal mask inside the chunk.
enum { RB = 32 };
static FILE *g_dumpa[NL];                                       // BN_DUMPY also takes attention layers: their inproj rows (NY_ATT floats)
static void attention_b(Att *w, const float *Y, int pos0, int nb, float *O) {
  const size_t rk = kv_row(g_ctk), rv = kv_row(g_ctv);
  if (w >= g_att && w < g_att + NL && g_dumpa[w - g_att]) fwrite(Y, 4, (size_t)nb * NY_ATT, g_dumpa[w - g_att]);
  for (int t = 0; t < nb; ++t) {
    const int pos = pos0 + t; const float *y = Y + (size_t)t * NY_ATT; float cs[NROT / 2], sn[NROT / 2];
    rope_row(pos, cs, sn);
    for (int g = 0; g < KVH; ++g) {
      float k[AHD]; memcpy(k, y + QH * 2 * AHD + g * AHD, AHD * 4); rmsnorm_w(k, w->kn, AHD); rope(k, cs, sn);
      kv_store(g_ctk, w->K + ((size_t)g * g_ctx + pos) * rk, k);
      kv_store(g_ctv, w->V + ((size_t)g * g_ctx + pos) * rv, y + QH * 2 * AHD + KVH * AHD + g * AHD);
    }
  }
  const float scale = 1.0f / sqrtf((float)AHD); const int n = pos0 + nb, nq = nb * GQ, nqp = (nq + 3) & ~3;
  #pragma omp parallel for schedule(static)
  for (int g = 0; g < KVH; ++g) {
    static __thread float q[MAXQ][AHD], acc[MAXQ][AHD], X[RB][AHD]; float mx[MAXQ], sum[MAXQ];
    for (int t = 0; t < nb; ++t) {
      const int pos = pos0 + t; const float *y = Y + (size_t)t * NY_ATT; float cs[NROT / 2], sn[NROT / 2];
      rope_row(pos, cs, sn);
      for (int h = 0; h < GQ; ++h) {
        const int H = g * GQ + h, j = t * GQ + h; memcpy(q[j], y + H * 2 * AHD, AHD * 4); rmsnorm_w(q[j], w->qn, AHD); rope(q[j], cs, sn);
        if (is_turbo(g_ctk)) { wht_fwd(q[j]); wht_fwd(q[j] + 128); }
        for (int i = 0; i < AHD; ++i) q[j][i] *= scale;
      }
    }
    for (int j = nq; j < nqp; ++j) memset(q[j], 0, sizeof q[j]);
    for (int j = 0; j < nqp; ++j) { memset(acc[j], 0, sizeof acc[j]); mx[j] = -1e30f; sum[j] = 0; }
    const uint8_t *K = w->K + (size_t)g * g_ctx * rk, *V = w->V + (size_t)g * g_ctx * rv;
    float *sc = malloc(sizeof(float) * nqp * (n + RB));          // sc[r][j]
    for (int r0 = 0; r0 < n; r0 += RB) {                         // scores
      const int m = n - r0 < RB ? n - r0 : RB, m4 = (m + 3) & ~3;
      for (int r = 0; r < m; ++r) kv_deq(g_ctk, K + (size_t)(r0 + r) * rk, X[r]);
      for (int r = m; r < m4; ++r) memset(X[r], 0, sizeof X[r]);
      for (int r = 0; r < m4; r += 4) for (int j = 0; j < nqp; j += 4) {
        float32x4_t c[4][4];
        for (int a = 0; a < 4; ++a) for (int b = 0; b < 4; ++b) c[a][b] = vdupq_n_f32(0);
        for (int i = 0; i < AHD; i += 4) {
          const float32x4_t k0 = vld1q_f32(X[r] + i), k1 = vld1q_f32(X[r + 1] + i), k2 = vld1q_f32(X[r + 2] + i), k3 = vld1q_f32(X[r + 3] + i);
          for (int b = 0; b < 4; ++b) {
            const float32x4_t qv = vld1q_f32(q[j + b] + i);
            c[0][b] = vfmaq_f32(c[0][b], k0, qv); c[1][b] = vfmaq_f32(c[1][b], k1, qv); c[2][b] = vfmaq_f32(c[2][b], k2, qv); c[3][b] = vfmaq_f32(c[3][b], k3, qv);
          }
        }
        for (int a = 0; a < 4; ++a) for (int b = 0; b < 4; ++b) sc[(size_t)(r0 + r + a) * nqp + j + b] = vaddvq_f32(c[a][b]);
      }
    }
    for (int r = 0; r < n; ++r) { const float *s = sc + (size_t)r * nqp; for (int j = 0; j < nq; ++j) if (r <= pos0 + j / GQ && s[j] > mx[j]) mx[j] = s[j]; }
    for (int r = 0; r < n; ++r) {
      float *s = sc + (size_t)r * nqp;
      for (int j = 0; j < nqp; ++j) { float e = (j < nq && r <= pos0 + j / GQ) ? expf(s[j] - mx[j]) : 0.0f; s[j] = e; sum[j] += e; }
    }
    for (int r0 = 0; r0 < n; r0 += RB) {                         // values
      const int m = n - r0 < RB ? n - r0 : RB;
      for (int r = 0; r < m; ++r) kv_deq(g_ctv, V + (size_t)(r0 + r) * rv, X[r]);
      for (int j = 0; j < nqp; j += 4) for (int i = 0; i < AHD; i += 16) {
        float32x4_t c[4][4];
        for (int b = 0; b < 4; ++b) for (int e = 0; e < 4; ++e) c[b][e] = vld1q_f32(acc[j + b] + i + 4 * e);
        for (int r = 0; r < m; ++r) {
          const float32x4_t p = vld1q_f32(sc + (size_t)(r0 + r) * nqp + j);
          const float32x4_t v0 = vld1q_f32(X[r] + i), v1 = vld1q_f32(X[r] + i + 4), v2 = vld1q_f32(X[r] + i + 8), v3 = vld1q_f32(X[r] + i + 12);
          c[0][0] = vfmaq_laneq_f32(c[0][0], v0, p, 0); c[0][1] = vfmaq_laneq_f32(c[0][1], v1, p, 0); c[0][2] = vfmaq_laneq_f32(c[0][2], v2, p, 0); c[0][3] = vfmaq_laneq_f32(c[0][3], v3, p, 0);
          c[1][0] = vfmaq_laneq_f32(c[1][0], v0, p, 1); c[1][1] = vfmaq_laneq_f32(c[1][1], v1, p, 1); c[1][2] = vfmaq_laneq_f32(c[1][2], v2, p, 1); c[1][3] = vfmaq_laneq_f32(c[1][3], v3, p, 1);
          c[2][0] = vfmaq_laneq_f32(c[2][0], v0, p, 2); c[2][1] = vfmaq_laneq_f32(c[2][1], v1, p, 2); c[2][2] = vfmaq_laneq_f32(c[2][2], v2, p, 2); c[2][3] = vfmaq_laneq_f32(c[2][3], v3, p, 2);
          c[3][0] = vfmaq_laneq_f32(c[3][0], v0, p, 3); c[3][1] = vfmaq_laneq_f32(c[3][1], v1, p, 3); c[3][2] = vfmaq_laneq_f32(c[3][2], v2, p, 3); c[3][3] = vfmaq_laneq_f32(c[3][3], v3, p, 3);
        }
        for (int b = 0; b < 4; ++b) for (int e = 0; e < 4; ++e) vst1q_f32(acc[j + b] + i + 4 * e, c[b][e]);
      }
    }
    free(sc);
    for (int t = 0; t < nb; ++t) for (int h = 0; h < GQ; ++h) {
      const int H = g * GQ + h, j = t * GQ + h;
      if (is_turbo(g_ctv)) { turbo_cpu_fwht_inverse(acc[j], 128); turbo_cpu_fwht_inverse(acc[j] + 128, 128); }
      const float *gate = Y + (size_t)t * NY_ATT + H * 2 * AHD + AHD, inv = 1.0f / sum[j]; float *o = O + (size_t)t * NO + H * AHD;
      for (int i = 0; i < AHD; ++i) o[i] = acc[j][i] * inv / (1.0f + expf(-gate[i]));
    }
  }
}
// ---- attention over an int4 KV cache on the NPU. Programs $M/attn/T{1,4}_B<bucket>
// (scripts/attn_npu.py ATT_MODE=perhead_fc KVU4=1). Cache per layer and kv head: uint4 codes [pos][256] (+8 offset, nibbles
// low-first) + f32 row scale, in the 256-point random-sign Hadamard basis (q gets the same rotation, the output the inverse).
// Measured on real layer-31 data: total error vs f32 8.2% (turbo2/turbo3 ~25%); per layer at 32k: 6.6 ms (CPU turbo 12-24).
// The cache lives in SEG-position segments (one dma-buf per layer, segment, kv head and array) allocated as the context reaches
// them, so context is bounded by RAM (16.9 KB/position over the 16 attention layers, like a q4_0 llama.cpp cache), not by a
// program size. Context <= SEG: one call of the full-softmax program T{1,4}_B<bucket>. Longer: one call per segment of the chunk
// program AC{1,4}_B<bucket> (ATT_PARTIAL=1: unnormalized output + row max + row sum), merged on the CPU (log-sum-exp, flash-decoding).
enum { NBK = 5, MAXSEG = 256 }; static const int g_bk[NBK] = { 1024, 2048, 4096, 8192, 16384 };
static int g_seg = 16384, g_bseg = NBK - 1;                   // segment size (env BN_SEG = any bucket; small values exercise the merge)
#define SEG g_seg
static int g_natt = -1, g_nseg, g_kvfloor = 2000; static void *g_ap[2][NBK], *g_apc[2][NBK];
typedef struct { Buf kc[KVH], vc[KVH], ks[KVH], vs[KVH], kcv[NBK][KVH], vcv[NBK][KVH], ksv[NBK][KVH], vsv[NBK][KVH]; } KSeg;
static KSeg *g_kseg[NL][MAXSEG]; static Buf g_aq[2], g_ao[2], g_aml[2], g_amask[2][NBK][2], g_azero[2]; static int g_amlen[2][NBK][2][MAXQ];
static float g_hs[AHD]; static double g_npuatt_ms;
#define KSEG(il, r) g_kseg[il][(r) / SEG]
#define KROW(il, A, g, r) ((uint8_t *)KSEG(il, r)->A[g].host + (size_t)((r) % SEG) * AHD / 2)   /* A = kc / vc */
#define KSC(il, A, g, r) (KSEG(il, r)->A[g].host + (r) % SEG)                                   /* A = ks / vs */
static void dcclean(const void *p, size_t n) {                 // clean the CPU data cache for [p, p+n) to the point of coherency
  uintptr_t a = (uintptr_t)p & ~(uintptr_t)63, e = (uintptr_t)p + n;   // (64 B lines, allowed at EL0); replaces whole-buffer FlushCache
  for (; a < e; a += 64) __asm__ volatile("dc cvac, %0" :: "r"(a) : "memory");
}
static void fwht256(float *x) {                                  // in place, unnormalized
  for (int len = 1; len < AHD; len <<= 1)
    for (int i = 0; i < AHD; i += len << 1)
      for (int j = i; j < i + len; ++j) { float a = x[j], b = x[j + len]; x[j] = a + b; x[j + len] = a - b; }
}
static void hrot(float *x) { for (int i = 0; i < AHD; ++i) x[i] *= g_hs[i]; fwht256(x); for (int i = 0; i < AHD; ++i) x[i] *= 1.0f / 16; }
static void hunrot(float *x) { fwht256(x); for (int i = 0; i < AHD; ++i) x[i] *= g_hs[i] / 16; }
static void q4row(const float *x, uint8_t *codes, float *scale) {   // per-row symmetric int4, MSE-searched clip -> nibbles (code+8)
  float amax = 0; for (int i = 0; i < AHD; ++i) amax = fmaxf(amax, fabsf(x[i]));
  static const float F[5] = { 1.0f, 0.9f, 0.8f, 0.7f, 0.6f }; float best = INFINITY, bs = 0;
  for (int f = 0; f < 5 && amax > 0; ++f) {
    const float sc = amax * F[f] / 7, inv = 1 / sc; float e = 0;
    for (int i = 0; i < AHD; ++i) { float c = fminf(fmaxf(rintf(x[i] * inv), -8), 7); float d = c * sc - x[i]; e += d * d; }
    if (e < best) { best = e; bs = sc; }
  }
  const float inv = bs > 0 ? 1 / bs : 0;
  for (int i = 0; i < AHD; i += 2) {
    int c0 = (int)fminf(fmaxf(rintf(x[i] * inv), -8), 7) + 8, c1 = (int)fminf(fmaxf(rintf(x[i + 1] * inv), -8), 7) + 8;
    codes[i / 2] = (uint8_t)(c0 | c1 << 4);
  }
  *scale = bs;
}
static long mem_avail_mb(void) {
  FILE *f = fopen("/proc/meminfo", "r"); char l[256]; long v = -1024;
  while (f && fgets(l, sizeof l, f)) if (sscanf(l, "MemAvailable: %ld kB", &v) == 1) break;
  if (f) fclose(f); return v / 1024;
}
static int seg_mb(void) { int na = 0; for (int il = 0; il < NL; ++il) na += is_attn(il); return (int)((double)na * KVH * 2 * ((double)SEG * AHD / 2 + SEG * 4) / (1 << 20) + 1); }
#include "att_frozen.inc"
static int natt_reserve(int npos) {                              // KV segments for positions [0, npos); 0 = refused (memory floor)
  const int need = (npos + SEG - 1) / SEG;
  while (g_nseg < need) {
    if (g_nseg >= MAXSEG) return 0;
    const long av = mem_avail_mb(); if (av - seg_mb() < g_kvfloor) return 0;
    for (int il = 0; il < NL; ++il) if (is_attn(il)) {
      if (g_w) { g_wseg[il][g_nseg] = w_new(); continue; }
      KSeg *c = calloc(1, sizeof *c);
      for (int g = 0; g < KVH; ++g) {
        c->kc[g] = buf_new((size_t)SEG * AHD / 2, NULL); c->vc[g] = buf_new((size_t)SEG * AHD / 2, NULL);
        c->ks[g] = buf_new((size_t)SEG * 4, NULL); c->vs[g] = buf_new((size_t)SEG * 4, NULL);
        c->kcv[g_bseg][g] = c->kc[g]; c->vcv[g_bseg][g] = c->vc[g]; c->ksv[g_bseg][g] = c->ks[g]; c->vsv[g_bseg][g] = c->vs[g];
      }
      g_kseg[il][g_nseg] = c;
    }
    g_nseg++;
  }
  return 1;
}
static void kseg_views(KSeg *c, int b) {                         // views of a segment for a smaller bucket (made on first use)
  if (c->kcv[b][0].buf) return;
  for (int g = 0; g < KVH; ++g) {
    c->kcv[b][g] = buf_view(&c->kc[g], (size_t)g_bk[b] * AHD / 2); c->vcv[b][g] = buf_view(&c->vc[g], (size_t)g_bk[b] * AHD / 2);
    c->ksv[b][g] = buf_view(&c->ks[g], (size_t)g_bk[b] * 4); c->vsv[b][g] = buf_view(&c->vs[g], (size_t)g_bk[b] * 4);
  }
}
static int natt_init(const char *md) {                           // load programs + masks; returns the max context (chunk programs present -> MAXSEG*SEG)
  unsigned st = 0x5eed1234u; for (int i = 0; i < AHD; ++i) { st = st * 1664525u + 1013904223u; g_hs[i] = (st >> 31) ? -1.0f : 1.0f; }
  if (getenv("BN_SEG")) { const int v = atoi(getenv("BN_SEG")); for (int b = 0; b < NBK; ++b) if (g_bk[b] == v) { g_seg = v; g_bseg = b; }
                          if (g_seg != v) { fprintf(stderr, "BN_SEG must be one of 1024..16384 (a bucket)\n"); exit(1); } }
  w_init(md);
  int chunks = 1;                                                // chunk programs AC* (all 10) -> used for every context length;
  for (int tv = 0; tv < 2; ++tv) for (int b = 0; b < NBK; ++b) { // otherwise the older full-softmax T* programs (context <= SEG;
    char p1[1024]; snprintf(p1, sizeof p1, "%s/attn/AC%d_B%d/p1.bin", md, tv ? 4 : 1, g_bk[b]); chunks &= file_exists(p1); }   // their exp flushes the tail)
  for (int tv = 0; tv < 2; ++tv) for (int b = 0; b < NBK; ++b) for (int pc = chunks; pc <= chunks; ++pc) {
    if (g_w) continue;                                           // all lengths run on the live-weight programs
    char d[1024], p0[1024], p1[1024], p2[1024]; const char *k = pc ? "AC" : "T";
    snprintf(d, sizeof d, "%s/attn/%s%d_B%d/desc.bin", md, k, tv ? 4 : 1, g_bk[b]);
    snprintf(p0, sizeof p0, "%s/attn/%s%d_B%d/p0.bin", md, k, tv ? 4 : 1, g_bk[b]); snprintf(p1, sizeof p1, "%s/attn/%s%d_B%d/p1.bin", md, k, tv ? 4 : 1, g_bk[b]);
    snprintf(p2, sizeof p2, "%s/attn/%s%d_B%d/p2.bin", md, k, tv ? 4 : 1, g_bk[b]);   // (row-sum ones vector, when present)
    void *gr = prog_reg(d, d, p0, p1, file_exists(p2) ? p2 : "/nonexistent", NULL, NULL, NULL); (pc ? g_apc : g_ap)[tv][b] = gr;
    if (pc) {                                                    // chunk program outputs: 0 = o [4, R, 256], 1 = (max, sum) [4, R, 2]
      void *ti; OK(Graph_GetOutputTensor(gr, 1, &ti), "chunk ml");
      if (TensorInfo_SizeBytes(ti) != (size_t)KVH * (tv ? 4 : 1) * GQ * 2 * 4) { fprintf(stderr, "%s: unexpected output layout\n", d); exit(1); }
    }
  }
  for (int tv = 0; tv < 2; ++tv) {
    const int R = (tv ? 4 : 1) * GQ;
    for (int b = 0; b < NBK; ++b) for (int sl = 0; sl < (b == g_bseg ? 2 : 1); ++sl) {   // slot 1: a full-size earlier segment, partly masked
      g_amask[tv][b][sl] = buf_new((size_t)R * g_bk[b] * 4, NULL);
      for (size_t i = 0; i < (size_t)R * g_bk[b]; ++i) g_amask[tv][b][sl].host[i] = -30000.0f;
      OK(Buffer_FlushCache(g_amask[tv][b][sl].buf), "flush mask"); for (int r = 0; r < R; ++r) g_amlen[tv][b][sl][r] = 0;
    }
    g_azero[tv] = buf_new((size_t)R * SEG * 4, NULL);            // every position of the segment visible
    g_aq[tv] = buf_new((size_t)KVH * R * AHD * 4, NULL); g_ao[tv] = buf_new((size_t)KVH * R * AHD * 4, NULL); g_aml[tv] = buf_new((size_t)KVH * R * 2 * 4, NULL);
  }
  if (getenv("BN_KV_FLOOR_MB")) g_kvfloor = atoi(getenv("BN_KV_FLOOR_MB"));
  return chunks || g_w ? MAXSEG * SEG : SEG;
}
static int g_natt_min = 0; static double g_cpuatt_ms;         // below this many cached positions the CPU kernel is cheaper than the call
static inline void q4deq(const uint8_t *row, float s, float *x) {  // 128 B of nibbles (code + 8, low first) -> 256 floats, NEON
  const float32x4_t vs = vdupq_n_f32(s); const int8x16_t e8 = vdupq_n_s8(8);
  for (int i = 0; i < AHD / 2; i += 16) {
    uint8x16_t b = vld1q_u8(row + i); int8x16_t lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(b, vdupq_n_u8(15))), e8), hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(b, 4)), e8);
    int8x16x2_t z = vzipq_s8(lo, hi);                              // element order: lo0 hi0 lo1 hi1 ...
    for (int h = 0; h < 2; ++h) {
      int16x8_t w0 = vmovl_s8(vget_low_s8(z.val[h])), w1 = vmovl_s8(vget_high_s8(z.val[h])); float *o = x + 2 * i + 16 * h;
      vst1q_f32(o, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(w0))), vs)); vst1q_f32(o + 4, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(w0))), vs));
      vst1q_f32(o + 8, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(w1))), vs)); vst1q_f32(o + 12, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(w1))), vs));
    }
  }
}
// CPU kernel over the same int4 Hadamard cache: q rows Q [4][R][256] (rotated, scaled), causal per token; output rotated -> AO
static void attention_q4cpu(int il, const float *Q, int R, int pos0, int nb, float *AO) {
  const int n = pos0 + nb, nq = nb * GQ, nqp = (nq + 3) & ~3;
  #pragma omp parallel for schedule(static)
  for (int g = 0; g < KVH; ++g) {
    static __thread float q[MAXQ][AHD], acc[MAXQ][AHD], X[RB][AHD]; float mx[MAXQ], sum[MAXQ];
    for (int j = 0; j < nqp; ++j) { if (j < nq) memcpy(q[j], Q + ((size_t)g * R + j) * AHD, AHD * 4); else memset(q[j], 0, sizeof q[j]); memset(acc[j], 0, sizeof acc[j]); mx[j] = -1e30f; sum[j] = 0; }
    float *sc = malloc(sizeof(float) * nqp * (n + RB));
    for (int r0 = 0; r0 < n; r0 += RB) {
      const int m = n - r0 < RB ? n - r0 : RB, m4 = (m + 3) & ~3;
      for (int r = 0; r < m; ++r) { uint8_t rw[AHD / 2]; float sw; if (g_w) { w_get(il, g, r0 + r, rw, NULL, &sw, NULL); q4deq(rw, sw, X[r]); } else q4deq(KROW(il, kc, g, r0 + r), *KSC(il, ks, g, r0 + r), X[r]); }   // (RB divides SEG)
      for (int r = m; r < m4; ++r) memset(X[r], 0, sizeof X[r]);
      for (int r = 0; r < m4; r += 4) for (int j = 0; j < nqp; j += 4) {
        float32x4_t cc[4][4];
        for (int a = 0; a < 4; ++a) for (int b = 0; b < 4; ++b) cc[a][b] = vdupq_n_f32(0);
        for (int i = 0; i < AHD; i += 4) {
          const float32x4_t k0 = vld1q_f32(X[r] + i), k1 = vld1q_f32(X[r + 1] + i), k2 = vld1q_f32(X[r + 2] + i), k3 = vld1q_f32(X[r + 3] + i);
          for (int b = 0; b < 4; ++b) { const float32x4_t qv = vld1q_f32(q[j + b] + i);
            cc[0][b] = vfmaq_f32(cc[0][b], k0, qv); cc[1][b] = vfmaq_f32(cc[1][b], k1, qv); cc[2][b] = vfmaq_f32(cc[2][b], k2, qv); cc[3][b] = vfmaq_f32(cc[3][b], k3, qv); }
        }
        for (int a = 0; a < 4; ++a) for (int b = 0; b < 4; ++b) sc[(size_t)(r0 + r + a) * nqp + j + b] = vaddvq_f32(cc[a][b]);
      }
    }
    for (int r = 0; r < n; ++r) { const float *s_ = sc + (size_t)r * nqp; for (int j = 0; j < nq; ++j) if (r <= pos0 + j / GQ && s_[j] > mx[j]) mx[j] = s_[j]; }
    for (int r = 0; r < n; ++r) { float *s_ = sc + (size_t)r * nqp;
      for (int j = 0; j < nqp; ++j) { float e = (j < nq && r <= pos0 + j / GQ) ? expf(s_[j] - mx[j]) : 0.0f; s_[j] = e; sum[j] += e; } }
    for (int r0 = 0; r0 < n; r0 += RB) {
      const int m = n - r0 < RB ? n - r0 : RB;
      for (int r = 0; r < m; ++r) { uint8_t rw[AHD / 2]; float sw; if (g_w) { w_get(il, g, r0 + r, NULL, rw, NULL, &sw); q4deq(rw, sw, X[r]); } else q4deq(KROW(il, vc, g, r0 + r), *KSC(il, vs, g, r0 + r), X[r]); }
      for (int j = 0; j < nqp; j += 4) for (int i = 0; i < AHD; i += 16) {
        float32x4_t cc[4][4];
        for (int b = 0; b < 4; ++b) for (int e = 0; e < 4; ++e) cc[b][e] = vld1q_f32(acc[j + b] + i + 4 * e);
        for (int r = 0; r < m; ++r) {
          const float32x4_t pv = vld1q_f32(sc + (size_t)(r0 + r) * nqp + j);
          const float32x4_t v0 = vld1q_f32(X[r] + i), v1 = vld1q_f32(X[r] + i + 4), v2 = vld1q_f32(X[r] + i + 8), v3 = vld1q_f32(X[r] + i + 12);
          cc[0][0] = vfmaq_laneq_f32(cc[0][0], v0, pv, 0); cc[0][1] = vfmaq_laneq_f32(cc[0][1], v1, pv, 0); cc[0][2] = vfmaq_laneq_f32(cc[0][2], v2, pv, 0); cc[0][3] = vfmaq_laneq_f32(cc[0][3], v3, pv, 0);
          cc[1][0] = vfmaq_laneq_f32(cc[1][0], v0, pv, 1); cc[1][1] = vfmaq_laneq_f32(cc[1][1], v1, pv, 1); cc[1][2] = vfmaq_laneq_f32(cc[1][2], v2, pv, 1); cc[1][3] = vfmaq_laneq_f32(cc[1][3], v3, pv, 1);
          cc[2][0] = vfmaq_laneq_f32(cc[2][0], v0, pv, 2); cc[2][1] = vfmaq_laneq_f32(cc[2][1], v1, pv, 2); cc[2][2] = vfmaq_laneq_f32(cc[2][2], v2, pv, 2); cc[2][3] = vfmaq_laneq_f32(cc[2][3], v3, pv, 2);
          cc[3][0] = vfmaq_laneq_f32(cc[3][0], v0, pv, 3); cc[3][1] = vfmaq_laneq_f32(cc[3][1], v1, pv, 3); cc[3][2] = vfmaq_laneq_f32(cc[3][2], v2, pv, 3); cc[3][3] = vfmaq_laneq_f32(cc[3][3], v3, pv, 3);
        }
        for (int b = 0; b < 4; ++b) for (int e = 0; e < 4; ++e) vst1q_f32(acc[j + b] + i + 4 * e, cc[b][e]);
      }
    }
    free(sc);
    for (int j = 0; j < nq; ++j) { const float inv = 1.0f / sum[j]; float *o = AO + ((size_t)g * R + j) * AHD; for (int i = 0; i < AHD; ++i) o[i] = acc[j][i] * inv; }
  }
}
static const float *natt_compute(int il, int tv, int pos0, int nb);
static Buf *amask_get(int tv, int b, int sl, int S, int len, int pos0, int nb, int R) {   // segment base S, len cached rows in it
  const int n = pos0 + nb; int full = len == g_bk[b], want[MAXQ];
  for (int r = 0; r < R; ++r) { const int t = r / GQ, e = (t < nb ? pos0 + t + 1 : n) - S; want[r] = e < 0 ? 0 : e > len ? len : e; full &= want[r] == g_bk[b]; }
  if (full && b == g_bseg) return &g_azero[tv];
  Buf *m = &g_amask[tv][b][sl];
  for (int r = 0; r < R; ++r) {                                  // causal mask, updated incrementally per row
    const int old = g_amlen[tv][b][sl][r], w = want[r]; float *row = m->host + (size_t)r * g_bk[b];
    if (w > old) { for (int j = old; j < w; ++j) row[j] = 0.0f; dcclean(row + old, (size_t)(w - old) * 4); }
    else if (w < old) { for (int j = w; j < old; ++j) row[j] = -30000.0f; dcclean(row + w, (size_t)(old - w) * 4); }
    g_amlen[tv][b][sl][r] = w;
  }
  return m;
}
static int g_npuatt_calls, g_natt_dbg;
static Buf g_aoS[2][MAXSEG], g_amlS[2][MAXSEG];                 // queued segments: one output pair per segment (0 = g_ao / g_aml)
static Buf *seg_out(int tv, int s, int ml) {
  if (!s) return ml ? &g_aml[tv] : &g_ao[tv];
  Buf *b = ml ? &g_amlS[tv][s] : &g_aoS[tv][s]; if (!b->buf) *b = buf_new(ml ? g_aml[tv].n : g_ao[tv].n, NULL); return b;
}
static void natt_call(void *prog, int il, int s, int b, int tv, Buf *mask, int nout, int queued) {
  KSeg *c = g_kseg[il][s]; kseg_views(c, b);
  Buf *ins[18], *outs[2] = { seg_out(tv, queued ? s : 0, 0), seg_out(tv, queued ? s : 0, 1) }; int k = 0; ins[k++] = &g_aq[tv];
  for (int g = 0; g < KVH; ++g) ins[k++] = &c->kcv[b][g];
  for (int g = 0; g < KVH; ++g) ins[k++] = &c->ksv[b][g];
  for (int g = 0; g < KVH; ++g) ins[k++] = &c->vcv[b][g];
  for (int g = 0; g < KVH; ++g) ins[k++] = &c->vsv[b][g];
  ins[k++] = mask; __asm__ volatile("dsb sy" ::: "memory");
  double t0 = now_ms(); npu_run_io(prog, ins, k, outs, nout); g_npuatt_calls++; if (queued) return;
  INV(g_ao[tv].buf, "inval o"); if (nout > 1) INV(g_aml[tv].buf, "inval ml");
  g_npuatt_ms += now_ms() - t0;
}
#include "att_prep.inc"
static int g_prep = -1;                                          // BN_PREP=0: plain loops
static void attention_npu(int il, const float *Y, int pos0, int nb, float *O) {
  if (g_prep < 0) { expf_init(); g_prep = !(getenv("BN_PREP") && !atoi(getenv("BN_PREP"))); }
  const Att *w = &g_att[il]; const int tv = nb > 1, T = tv ? MAXB : 1, R = T * GQ, n = pos0 + nb;
  if (!natt_reserve(n)) { fprintf(stderr, "\n[bonsai_npu] KV segment for position %d refused: MemAvailable %ld MB, segment %d MB, floor %d MB (BN_KV_FLOOR_MB)\n", n, mem_avail_mb(), seg_mb(), g_kvfloor); exit(4); }
  for (int t = 0; g_prep && t < nb; ++t) {                       // same as the two plain loops below, vectorized
    const int pos = pos0 + t; const float *y = Y + (size_t)t * NY_ATT, *cs, *sn; rope_tab_row(pos, &cs, &sn);
    float k[KVH][AHD], v[AHD], *p[4] = { k[0], k[1], k[2], k[3] }; memcpy(k, y + QH * 2 * AHD, sizeof k); norms4(p, w->kn);
    for (int g = 0; g < KVH; ++g) {
      rope(k[g], cs, sn); hrot_v(k[g], 1.0f); memcpy(v, y + QH * 2 * AHD + KVH * AHD + g * AHD, AHD * 4); hrot_v(v, 1.0f);
      if (g_w) { uint8_t rk[AHD / 2], rv[AHD / 2]; float a, b; q4row_v(k[g], rk, &a); q4row_v(v, rv, &b); w_put(il, g, pos, rk, rv, a, b); continue; }
      uint8_t *kr = KROW(il, kc, g, pos), *vr = KROW(il, vc, g, pos); float *ksp = KSC(il, ks, g, pos), *vsp = KSC(il, vs, g, pos);
      q4row_v(k[g], kr, ksp); q4row_v(v, vr, vsp); dcclean(kr, AHD / 2); dcclean(vr, AHD / 2); dcclean(ksp, 4); dcclean(vsp, 4);
    }
  }
  for (int t = 0; !g_prep && t < nb; ++t) {                      // new K/V rows -> cache (rotated, int4)
    const int pos = pos0 + t; const float *y = Y + (size_t)t * NY_ATT; float cs[NROT / 2], sn[NROT / 2];
    rope_row(pos, cs, sn);
    for (int g = 0; g < KVH; ++g) {
      float k[AHD], v[AHD]; memcpy(k, y + QH * 2 * AHD + g * AHD, AHD * 4); rmsnorm_w(k, w->kn, AHD); rope(k, cs, sn); hrot(k);
      memcpy(v, y + QH * 2 * AHD + KVH * AHD + g * AHD, AHD * 4); hrot(v);
      if (g_w) { uint8_t rk[AHD / 2], rv[AHD / 2]; float a, b; q4row(k, rk, &a); q4row(v, rv, &b); w_put(il, g, pos, rk, rv, a, b); continue; }
      uint8_t *kr = KROW(il, kc, g, pos), *vr = KROW(il, vc, g, pos); float *ksp = KSC(il, ks, g, pos), *vsp = KSC(il, vs, g, pos);
      q4row(k, kr, ksp); q4row(v, vr, vsp);
      dcclean(kr, AHD / 2); dcclean(vr, AHD / 2); dcclean(ksp, 4); dcclean(vsp, 4);
    }
  }
  float *Q = g_aq[tv].host; memset(Q, 0, g_aq[tv].n);
  for (int t = 0; g_prep && t < nb; ++t) {
    const float *y = Y + (size_t)t * NY_ATT, *cs, *sn; rope_tab_row(pos0 + t, &cs, &sn);
    for (int H = 0; H < QH; H += 4) {
      float *p[4]; for (int j = 0; j < 4; ++j) { p[j] = Q + ((size_t)((H + j) / GQ) * R + t * GQ + (H + j) % GQ) * AHD; memcpy(p[j], y + (H + j) * 2 * AHD, AHD * 4); }
      norms4(p, w->qn); for (int j = 0; j < 4; ++j) { rope(p[j], cs, sn); hrot_v(p[j], 1.0f / 16); }
    }
  }
  for (int t = 0; !g_prep && t < nb; ++t) {                      // queries: norm, rope, rotate, scale; row (kvh, t*6 + h%6)
    const int pos = pos0 + t; const float *y = Y + (size_t)t * NY_ATT; float cs[NROT / 2], sn[NROT / 2];
    rope_row(pos, cs, sn);
    for (int H = 0; H < QH; ++H) {
      float *q = Q + ((size_t)(H / GQ) * R + t * GQ + H % GQ) * AHD; memcpy(q, y + H * 2 * AHD, AHD * 4);
      rmsnorm_w(q, w->qn, AHD); rope(q, cs, sn); hrot(q); for (int i = 0; i < AHD; ++i) q[i] *= 1.0f / 16;
    }
  }
  const float *AO = natt_compute(il, tv, pos0, nb);
  for (int t = 0; t < nb; ++t) for (int H = 0; H < QH; ++H) {    // un-rotate + output gate
    float o[AHD]; memcpy(o, AO + ((size_t)(H / GQ) * R + t * GQ + H % GQ) * AHD, AHD * 4);
    const float *gate = Y + (size_t)t * NY_ATT + H * 2 * AHD + AHD; float *dst = O + (size_t)t * NO + H * AHD;
    if (g_prep) { fwht256_v(o); for (int i = 0; i < AHD; ++i) o[i] *= g_hs[i] / 16; gate_v(dst, o, gate); continue; }
    hunrot(o);
    for (int i = 0; i < AHD; ++i) dst[i] = o[i] / (1.0f + expf(-gate[i]));
  }
}
// g_aq[tv] (rotated, scaled queries) x cache -> rotated outputs [4][R][256]. CPU-written results go to g_aoc, never into the NPU
// output dma-buf g_ao: dirty CPU lines there get written back over the next NPU result (seen as call-to-call drift, 2026-11-05)
static float g_aoc[2][KVH * MAXQ * AHD];
static const float *natt_compute(int il, int tv, int pos0, int nb) {
  const int R = (tv ? MAXB : 1) * GQ, n = pos0 + nb; float *Q = g_aq[tv].host;
  if (n < g_natt_min) {                                          // short context: same cache, CPU kernel (no NPU call)
    double t1 = now_ms(); attention_q4cpu(il, Q, R, pos0, nb, g_aoc[tv]); g_cpuatt_ms += now_ms() - t1; return g_aoc[tv];
  } else if (g_w) { return natt_compute_w(il, tv, pos0, nb);
  } else if (n <= SEG && !g_apc[tv][NBK - 1]) {                  // one segment, no chunk programs: full-softmax program
    int b = 0; while (g_bk[b] < n) ++b;
    Buf *mk = amask_get(tv, b, 0, 0, n, pos0, nb, R); dcclean(Q, (size_t)KVH * R * AHD * 4);
    natt_call(g_ap[tv][b], il, 0, b, tv, mk, 1, 0); return g_ao[tv].host;
  } else {                                                       // chunk per segment + CPU merge (log-sum-exp)
    static float acc[KVH * MAXQ][AHD], M[KVH * MAXQ], L[KVH * MAXQ]; const int ns = (n + SEG - 1) / SEG, nq = nb * GQ;
    for (int g = 0; g < KVH; ++g) for (int j = 0; j < nq; ++j) { M[g * MAXQ + j] = -INFINITY; L[g * MAXQ + j] = 0; memset(acc[g * MAXQ + j], 0, AHD * 4); }
    dcclean(Q, (size_t)KVH * R * AHD * 4);
    const int qs = g_q && ns > 1 && !g_natt_dbg;                 // submit every segment, then merge (a partial mask of an older segment
    if (qs) { const double t1 = now_ms();                        // shares one buffer: wait before it is rewritten)
      for (int s = 0; s < ns; ++s) {
        const int S = s * SEG, len = n - S < SEG ? n - S : SEG; int b = 0; while (g_bk[b] < len) ++b;
        if (s < ns - 1 && pos0 < S + SEG) q_drain();
        Buf *mk = amask_get(tv, b, s == ns - 1 ? 0 : 1, S, len, pos0, nb, R); if (s < ns - 1 && b != g_bseg) { fprintf(stderr, "segment bucket\n"); exit(1); }
        natt_call(g_apc[tv][b], il, s, b, tv, mk, 2, 1);
      }
      q_drain(); g_npuatt_ms += now_ms() - t1; }
    for (int s = 0; s < ns; ++s) {
      const int S = s * SEG, len = n - S < SEG ? n - S : SEG; int b = 0; while (g_bk[b] < len) ++b;
      if (qs) { INV(seg_out(tv, s, 0)->buf, "inval seg o"); INV(seg_out(tv, s, 1)->buf, "inval seg ml"); }
      else {
        Buf *mk = amask_get(tv, b, s == ns - 1 ? 0 : 1, S, len, pos0, nb, R);
        if (s < ns - 1 && b != g_bseg) { fprintf(stderr, "segment bucket\n"); exit(1); }
        natt_call(g_apc[tv][b], il, s, b, tv, mk, 2, 0);
      }
      const float *o = seg_out(tv, qs ? s : 0, 0)->host, *ml = seg_out(tv, qs ? s : 0, 1)->host;
      if (g_natt_dbg) for (int g = 0; g < KVH; ++g) for (int j = 0; j < nq; ++j) {   // per-segment CPU reference of (o, m, l)
        const int r = g * R + j, lim = pos0 + j / GQ + 1 - S; const int nv = lim < len ? lim : len; const float *q = Q + (size_t)r * AHD;
        double m = -1e30, l = 0; static float sc[16384], x[AHD]; double ov[AHD] = { 0 };
        for (int p = 0; p < nv; ++p) { q4deq(KROW(il, kc, g, S + p), *KSC(il, ks, g, S + p), x); double d = 0; for (int i = 0; i < AHD; ++i) d += (double)q[i] * x[i]; sc[p] = d; if (d > m) m = d; }
        double lftz = 0; for (int p = 0; p < nv; ++p) { const double e = exp(sc[p] - m); if (e >= 6.1035e-5) lftz += e; }
        for (int p = 0; p < nv; ++p) { const double e = exp(sc[p] - m); l += e; q4deq(KROW(il, vc, g, S + p), *KSC(il, vs, g, S + p), x); for (int i = 0; i < AHD; ++i) ov[i] += e * x[i]; }
        const double ln = ml[2 * r + 1]; double dd = 0, aa = 0, bb = 0, de = 0;    // normalized outputs o/l (factor-free)
        for (int i = 0; i < AHD; ++i) { const double x1 = ov[i] / l, x2 = o[(size_t)r * AHD + i] / ln; dd += x1 * x2; aa += x1 * x1; bb += x2 * x2; de += (x1 - x2) * (x1 - x2); }
        const double c = dd / sqrt(aa * bb + 1e-30), rel = sqrt(de / (aa + 1e-30));
        if (c < 0.9999 || rel > 0.01)
          fprintf(stderr, "  seg %d b %d g %d j %2d (vis %5d): NPU m %9.3f l/CPU l %.6f | CPU m %9.3f l %10.3f (fp16-FTZ %10.3f) | o/l cos %.6f rel %.4f\n", s, g_bk[b], g, j, nv, ml[2 * r], ln / l, m, l, lftz, c, rel);
        else if (j == 0 && g == 0) fprintf(stderr, "  ok seg %d g0 j0: l ratio %.6f rel %.5f\n", s, ln / l, rel);
      }
      for (int g = 0; g < KVH; ++g) for (int j = 0; j < nq; ++j) {
        const int r = g * R + j, a = g * MAXQ + j; const float m = ml[2 * r], l = ml[2 * r + 1];
        if (m <= -20000.0f) continue;                            // row sees nothing in this segment
        const float Mn = m > M[a] ? m : M[a], so = expf(M[a] - Mn), sc = expf(m - Mn); float *ac = acc[a]; const float *os = o + (size_t)r * AHD;
        for (int i = 0; i < AHD; ++i) ac[i] = ac[i] * so + os[i] * sc;
        L[a] = L[a] * so + l * sc; M[a] = Mn;
      }
    }
    for (int g = 0; g < KVH; ++g) for (int j = 0; j < nq; ++j) {
      const int a = g * MAXQ + j; const float inv = 1.0f / L[a]; float *dst = g_aoc[tv] + (size_t)(g * R + j) * AHD;
      for (int i = 0; i < AHD; ++i) dst[i] = acc[a][i] * inv;
    }
    return g_aoc[tv];
  }
}
// BN_NATT_TEST=n1,n2,...: layer-3 cache filled with n synthetic rows (Gaussian keys/values in the rotated basis, plus spiky "needle"
// keys of different strengths in every segment); NPU (one program, or segments + merge) vs the CPU int4 kernel on the same cache
static int natt_test(const char *list) {
  if (getenv("BN_W_STRESS")) return w_stress(atoi(getenv("BN_W_STRESS")));
  const int il = 3; unsigned st = 777; g_natt_dbg = getenv("BN_NATT_DBG") != NULL; g_q = getenv("BN_QTEST") != NULL;
  #define GAU() ({ float _a = 0; for (int _i = 0; _i < 4; ++_i) { st = st * 1664525u + 1013904223u; _a += (st >> 8) / 16777216.0f - 0.5f; } _a * 1.7320508f; })
  for (const char *p = list; *p; ) {
    const int n = atoi(p); while (*p && *p != ',') ++p; if (*p) ++p;
    if (!natt_reserve(n)) { fprintf(stderr, "natt_test: no memory for %d positions\n", n); return 1; }
    static float u[KVH][AHD]; for (int g = 0; g < KVH; ++g) { float nn = 0; for (int i = 0; i < AHD; ++i) { u[g][i] = GAU(); nn += u[g][i] * u[g][i]; } nn = 1 / sqrtf(nn); for (int i = 0; i < AHD; ++i) u[g][i] *= nn; }
    double tf = now_ms();
    for (int pos = 0; pos < n; ++pos) for (int g = 0; g < KVH; ++g) {
      float k[AHD], v[AHD]; const int spike = (pos % 4093 == 17) ? 1 + (pos / 4093) % 5 : 0;   // needles: score ~ 3..15 above the noise
      for (int i = 0; i < AHD; ++i) { k[i] = GAU() * (spike ? 0.3f : 1.0f) + spike * 3.0f * u[g][i]; v[i] = GAU(); }
      if (spike) { float nn = 0; for (int i = 0; i < AHD; ++i) nn += k[i] * k[i]; nn = 16 / sqrtf(nn); for (int i = 0; i < AHD; ++i) k[i] *= nn * (0.2f + 0.16f * spike); }
      if (g_w) { uint8_t rk[AHD / 2], rv[AHD / 2]; float a, b; q4row(k, rk, &a); q4row(v, rv, &b); w_put(il, g, pos, rk, rv, a, b); continue; }
      q4row(k, KROW(il, kc, g, pos), KSC(il, ks, g, pos)); q4row(v, KROW(il, vc, g, pos), KSC(il, vs, g, pos));
    }
    for (int s = 0; !g_w && s < g_nseg; ++s) for (int g = 0; g < KVH; ++g) { KSeg *c = g_kseg[il][s];
      OK(Buffer_FlushCache(c->kc[g].buf), "f"); OK(Buffer_FlushCache(c->vc[g].buf), "f"); OK(Buffer_FlushCache(c->ks[g].buf), "f"); OK(Buffer_FlushCache(c->vs[g].buf), "f"); }
    fprintf(stderr, "natt_test n=%d: filled %d segments in %.1f s\n", n, g_nseg, (now_ms() - tf) / 1e3);
    for (int tv = 0; tv < 2; ++tv) {
      const int nb = tv ? MAXB : 1, R = nb * GQ, pos0 = n - nb; float *Q = g_aq[tv].host;
      for (int g = 0; g < KVH; ++g) for (int j = 0; j < R; ++j) for (int i = 0; i < AHD; ++i)
        Q[((size_t)g * R + j) * AHD + i] = (j % 3 == 0 ? 16.0f * u[g][i] : GAU()) / 16;           // every 3rd row aims at the needles
      const size_t no = (size_t)KVH * R * AHD; float *ref = malloc(no * 4);
      const int keep = g_natt_min; g_natt_min = 1 << 30; double t0 = now_ms(); memcpy(ref, natt_compute(il, tv, pos0, nb), no * 4); double tc = now_ms() - t0;
      g_natt_min = 0; const float *res = natt_compute(il, tv, pos0, nb); const int c0 = g_npuatt_calls; t0 = now_ms();
      for (int r = 0; r < 5; ++r) res = natt_compute(il, tv, pos0, nb);
      const double tn = (now_ms() - t0) / 5; const int calls = (g_npuatt_calls - c0) / 5; g_natt_min = keep;
      double num = 0, den = 0, dot = 0, na = 0, worst = 1;
      for (int g = 0; g < KVH; ++g) for (int j = 0; j < R; ++j) {
        const float *a = res + ((size_t)g * R + j) * AHD, *b = ref + ((size_t)g * R + j) * AHD; double d1 = 0, aa = 0, bb = 0;
        for (int i = 0; i < AHD; ++i) { double d = a[i] - b[i]; num += d * d; den += (double)b[i] * b[i]; dot += (double)a[i] * b[i]; na += (double)a[i] * a[i]; d1 += (double)a[i] * b[i]; aa += (double)a[i] * a[i]; bb += (double)b[i] * b[i]; }
        const double c = d1 / sqrt(aa * bb + 1e-30); if (c < worst) worst = c;
      }
      printf("n %6d T=%d: NPU %d call(s) %6.2f ms/layer | CPU int4 %7.1f ms | rel %.2e cos %.7f worst row cos %.6f\n", n, nb, calls, tn, tc, sqrt(num / den), dot / sqrt(na * den), worst);
      free(ref);
    }
  }
  return 0;
}
static void attention_any(int il, const float *Y, int pos0, int nb, float *O) {
  if (g_natt > 0) attention_npu(il, Y, pos0, nb, O); else attention_b(&g_att[il], Y, pos0, nb, O);
}
static void attention(Att *w, const float *y, int pos, float *o) { attention_b(w, y, pos, 1, o); }

// BN_ATTN_BENCH=<n>: one attention layer, random q/k/v with n cached positions; each KV format vs f32 (no NPU, no model)
static int attn_bench(int n) {
  static float qn[AHD], kn[AHD]; for (int i = 0; i < AHD; ++i) qn[i] = kn[i] = 1;
  float *y = malloc(NY_ATT * 4), *o[4]; unsigned s = 12345; g_ctx = n;
  #define RND() ((s = s * 1664525u + 1013904223u) >> 8) / 16777216.0f * 2 - 1
  for (int f = 0; f < 4; ++f) {
    g_ctk = g_ctv = f; Att a = { qn, kn, calloc((size_t)KVH * n, kv_row(f)), calloc((size_t)KVH * n, kv_row(f)) }; s = 12345;
    for (int t = 0; t < n - 1; ++t) for (int g = 0; g < KVH; ++g) {             // cached rows: unit-norm-ish keys, random values
      float k[AHD], v[AHD]; for (int i = 0; i < AHD; ++i) { k[i] = RND(); v[i] = RND(); }
      kv_store(f, a.K + ((size_t)g * n + t) * kv_row(f), k); kv_store(f, a.V + ((size_t)g * n + t) * kv_row(f), v);
    }
    for (int i = 0; i < NY_ATT; ++i) y[i] = RND() * 3;
    o[f] = malloc(NO * 4); attention(&a, y, n - 1, o[f]); double t0 = now_ms(); for (int r = 0; r < 3; ++r) attention(&a, y, n - 1, o[f]);
    double ms = (now_ms() - t0) / 3; double num = 0, den = 0, c = 0, na = 0, nb = 0;
    for (int i = 0; i < NO; ++i) { double d = o[f][i] - o[0][i]; num += d * d; den += (double)o[0][i] * o[0][i]; c += (double)o[f][i] * o[0][i]; na += (double)o[f][i] * o[f][i]; }
    nb = den; printf("ctx %7d %-6s KV %6.1f MB/layer  attention %8.2f ms/layer  vs f32: rel %.2e cos %.6f\n", n, kv_name(f),
                     2.0 * KVH * n * kv_row(f) / 1e6, ms, sqrt(num / den), c / sqrt(na * nb));
    free(a.K); free(a.V);
  }
  return 0;
}
static unsigned g_rs = 99;
#define R1() (((g_rs = g_rs * 1664525u + 1013904223u) >> 8) / 16777216.0f * 2 - 1)
// scalar float64 attention over an already filled cache (rows 0 .. pos0+nb-1), same math as attention_b (reference for the self-test)
static void attn_ref(Att *w, const float *Y, int pos0, int nb, float *O) {
  const size_t rk = kv_row(g_ctk), rv = kv_row(g_ctv); float kr[AHD], vr[AHD];
  for (int t = 0; t < nb; ++t) {
    const int pos = pos0 + t; const float *y = Y + (size_t)t * NY_ATT; float cs[NROT / 2], sn[NROT / 2];
    rope_row(pos, cs, sn);
    for (int H = 0; H < QH; ++H) {
      const int g = H / GQ; float q[AHD]; memcpy(q, y + H * 2 * AHD, AHD * 4); rmsnorm_w(q, w->qn, AHD); rope(q, cs, sn);
      if (is_turbo(g_ctk)) { wht_fwd(q); wht_fwd(q + 128); }
      double *sc = malloc(sizeof(double) * (pos + 1)), mx = -1e300, sum = 0, acc[AHD] = { 0 };
      for (int r = 0; r <= pos; ++r) { kv_deq(g_ctk, w->K + ((size_t)g * g_ctx + r) * rk, kr); double d = 0; for (int i = 0; i < AHD; ++i) d += (double)q[i] * kr[i]; sc[r] = d / 16.0; if (sc[r] > mx) mx = sc[r]; }
      for (int r = 0; r <= pos; ++r) { double e = exp(sc[r] - mx); sum += e; kv_deq(g_ctv, w->V + ((size_t)g * g_ctx + r) * rv, vr); for (int i = 0; i < AHD; ++i) acc[i] += e * vr[i]; }
      float a[AHD]; for (int i = 0; i < AHD; ++i) a[i] = (float)(acc[i] / sum);
      if (is_turbo(g_ctv)) { turbo_cpu_fwht_inverse(a, 128); turbo_cpu_fwht_inverse(a + 128, 128); }
      const float *gate = y + H * 2 * AHD + AHD; for (int i = 0; i < AHD; ++i) O[(size_t)t * NO + H * AHD + i] = a[i] / (1.0f + expf(-gate[i]));
      free(sc);
    }
  }
}
// BN_SELFTEST=1: batched CPU paths (attention_b / deltanet_b for 4 tokens, q1_rows) vs the token-by-token ones, random data
static double relerr(const float *a, const float *b, size_t n) { double e = 0, r = 0; for (size_t i = 0; i < n; ++i) { double d = a[i] - b[i]; e += d * d; r += (double)b[i] * b[i]; } return sqrt(e / (r + 1e-30)); }
static int selftest(void) {
  unsigned s = 777; g_rs = 777; float *Y = malloc(sizeof(float) * MAXB * NY_LIN), *O1 = malloc(sizeof(float) * MAXB * NO), *O2 = malloc(sizeof(float) * MAXB * NO);
  static float qn[AHD], kn[AHD]; for (int i = 0; i < AHD; ++i) { qn[i] = 1 + 0.1f * R1(); kn[i] = 1 + 0.1f * R1(); }
  for (int f = 0; f < 4; ++f) {
    const int n0 = 37; g_ctx = 64; g_ctk = g_ctv = f; size_t rk = kv_row(f);
    Att a = { qn, kn, calloc((size_t)KVH * g_ctx, rk), calloc((size_t)KVH * g_ctx, rk) }, b = a;
    for (int t = 0; t < n0; ++t) for (int g = 0; g < KVH; ++g) {
      float k[AHD], v[AHD]; for (int i = 0; i < AHD; ++i) { k[i] = R1(); v[i] = R1(); }
      kv_store(f, a.K + ((size_t)g * g_ctx + t) * rk, k); kv_store(f, a.V + ((size_t)g * g_ctx + t) * rk, v);
    }
    b.K = malloc((size_t)KVH * g_ctx * rk); b.V = malloc((size_t)KVH * g_ctx * rk);
    memcpy(b.K, a.K, (size_t)KVH * g_ctx * rk); memcpy(b.V, a.V, (size_t)KVH * g_ctx * rk);
    for (int i = 0; i < MAXB * NY_ATT; ++i) Y[i] = R1() * 3;
    attention_b(&a, Y, n0, MAXB, O1); for (int t = 0; t < MAXB; ++t) attention(&b, Y + (size_t)t * NY_ATT, n0 + t, O2 + (size_t)t * NO);
    float *O3 = malloc(sizeof(float) * MAXB * NO); attn_ref(&b, Y, n0, MAXB, O3);
    printf("attention %-6s 4 tokens at pos %d: batched vs token-by-token rel %.2e, vs scalar f64 reference rel %.2e\n", kv_name(f), n0,
           relerr(O1, O2, (size_t)MAXB * NO), relerr(O1, O3, (size_t)MAXB * NO)); free(O3);
    free(a.K); free(a.V); free(b.K); free(b.V);
  }
  static float conv[NCONV * 4], A[VH], dt[VH], nw[HD];
  for (int i = 0; i < NCONV * 4; ++i) conv[i] = R1() * 0.5f;
  for (int i = 0; i < VH; ++i) { A[i] = -fabsf(R1()); dt[i] = R1(); } for (int i = 0; i < HD; ++i) nw[i] = 1 + 0.1f * R1();
  Lin l1 = { conv, A, dt, nw, NULL, NULL, NULL, calloc(NCONV * 3, 4), calloc((size_t)VH * HD * HD, 4) }, l2 = l1;
  l2.cst = calloc(NCONV * 3, 4); l2.S = calloc((size_t)VH * HD * HD, 4);
  for (int rep = 0; rep < 3; ++rep) {                            // 3 chunks so the conv and recurrent state carry across chunks
    for (int i = 0; i < MAXB * NY_LIN; ++i) Y[i] = R1();
    deltanet_b(&l1, Y, MAXB, Y + AOFF, NY_LIN, O1, 0); for (int t = 0; t < MAXB; ++t) deltanet(&l2, Y + (size_t)t * NY_LIN, O2 + (size_t)t * NO);
    printf("deltanet chunk %d: batched vs token-by-token rel %.2e, state rel %.2e\n", rep, relerr(O1, O2, (size_t)MAXB * NO), relerr(l1.S, l2.S, (size_t)VH * HD * HD));
  }
  {                                                              // speculative: verify 4 rows into the copies, commit 2 -> == 2 rows in place
    Lin a = l1, b = l1; a.cst = calloc(NCONV * 3, 4); a.S = calloc((size_t)VH * HD * HD, 4); a.cstn = calloc(NCONV * 3, 4); a.Sn = calloc((size_t)VH * HD * HD, 4);
    b.cst = calloc(NCONV * 3, 4); b.S = calloc((size_t)VH * HD * HD, 4);
    for (int i = 0; i < MAXB * NY_LIN; ++i) Y[i] = R1();
    deltanet_b(&a, Y, MAXB, Y + AOFF, NY_LIN, O1, 0); deltanet_b(&b, Y, MAXB, Y + AOFF, NY_LIN, O2, 0);   // same committed history
    for (int i = 0; i < MAXB * NY_LIN; ++i) Y[i] = R1();
    deltanet_b(&a, Y, MAXB, Y + AOFF, NY_LIN, O1, 1);                              // verify 4 (committed state untouched)
    deltanet_b(&a, Y, 2, Y + AOFF, NY_LIN, O1, 1); float *t = a.S; a.S = a.Sn; a.Sn = t; t = a.cst; a.cst = a.cstn; a.cstn = t;   // redo 2, commit
    deltanet_b(&b, Y, 2, Y + AOFF, NY_LIN, O2, 0);
    printf("deltanet speculative verify 4 + commit 2 vs 2 in place: out rel %.2e, state rel %.2e, conv rel %.2e\n", relerr(O1, O2, (size_t)2 * NO),
           relerr(a.S, b.S, (size_t)VH * HD * HD), relerr(a.cst, b.cst, NCONV * 3));
  }
  const int nr = 96; uint8_t *W = malloc((size_t)nr * (D / 128) * 18); float *x = malloc(sizeof(float) * MAXB * D), o1[MAXB * 96], o2[MAXB * 96];
  for (size_t i = 0; i < (size_t)nr * (D / 128); ++i) { uint8_t *bk = W + i * 18; _Float16 d = (_Float16)(0.01f + 0.02f * fabsf(R1())); memcpy(bk, &d, 2); for (int j = 0; j < 16; ++j) bk[2 + j] = (uint8_t)(s = s * 1664525u + 1013904223u) >> 24; }
  for (int i = 0; i < MAXB * D; ++i) x[i] = R1();
  q1_rows(W, nr, x, MAXB, o1, nr);
  for (int t = 0; t < MAXB; ++t) for (int r = 0; r < nr; ++r) {
    double acc = 0; const uint8_t *row = W + (size_t)r * (D / 128) * 18;
    for (int g = 0; g < D / 128; ++g) { float d = h2f((uint16_t)(row[g * 18] | row[g * 18 + 1] << 8)); for (int i = 0; i < 128; ++i) acc += (((row[g * 18 + 2 + i / 8] >> (i % 8)) & 1) ? d : -d) * x[(size_t)t * D + g * 128 + i]; }
    o2[t * nr + r] = (float)acc;
  }
  printf("q1_rows 96 x 5120, 4 tokens vs scalar: rel %.2e\n", relerr(o1, o2, (size_t)MAXB * nr));
  return 0;
}
// BN_BENCH4=<n>: CPU cost of one 4-token prefill chunk at context n (default KV formats), random data, no NPU / model
static int bench4(int n) {
  float *Y = malloc(sizeof(float) * MAXB * NY_LIN), *O = malloc(sizeof(float) * MAXB * NO);
  static float qn[AHD], kn[AHD]; for (int i = 0; i < AHD; ++i) qn[i] = kn[i] = 1;
  g_ctx = n + 8; size_t rk = kv_row(g_ctk), rv = kv_row(g_ctv);
  Att a = { qn, kn, calloc((size_t)KVH * g_ctx, rk), calloc((size_t)KVH * g_ctx, rv) };
  for (int t = 0; t < n; ++t) for (int g = 0; g < KVH; ++g) {
    float k[AHD], v[AHD]; for (int i = 0; i < AHD; ++i) { k[i] = R1(); v[i] = R1(); }
    kv_store(g_ctk, a.K + ((size_t)g * g_ctx + t) * rk, k); kv_store(g_ctv, a.V + ((size_t)g * g_ctx + t) * rv, v);
  }
  for (int i = 0; i < MAXB * NY_LIN; ++i) Y[i] = R1();
  double t0, ta = 1e9; for (int r = 0; r < 12; ++r) { t0 = now_ms(); attention_b(&a, Y, n, MAXB, O); double d = now_ms() - t0; if (d < ta) ta = d; }
  static float conv[NCONV * 4], A[VH], dt[VH], nw[HD]; for (int i = 0; i < NCONV * 4; ++i) conv[i] = R1() * 0.5f;
  for (int i = 0; i < VH; ++i) { A[i] = -fabsf(R1()); dt[i] = R1(); } for (int i = 0; i < HD; ++i) nw[i] = 1;
  Lin l = { conv, A, dt, nw, NULL, NULL, NULL, calloc(NCONV * 3, 4), calloc((size_t)VH * HD * HD, 4) };
  double td = 1e9; for (int r = 0; r < 12; ++r) { t0 = now_ms(); deltanet_b(&l, Y, MAXB, Y + AOFF, NY_LIN, O, 0); double d = now_ms() - t0; if (d < td) td = d; }
  double t1 = 1e9; for (int r = 0; r < 20; ++r) { t0 = now_ms(); deltanet(&l, Y, O); double d = now_ms() - t0; if (d < t1) t1 = d; }
  {                                                              // realistic: 48 layers' states, cycled (state cold in cache each time)
    static Lin L48[48]; for (int i = 0; i < 48; ++i) { L48[i] = l; L48[i].cst = calloc(NCONV * 3, 4); L48[i].S = malloc((size_t)VH * HD * HD * 4); for (size_t k = 0; k < (size_t)VH * HD * HD; ++k) L48[i].S[k] = 0.01f * R1(); }
    double best = 1e9; for (int rep = 0; rep < 5; ++rep) { t0 = now_ms(); for (int i = 0; i < 48; ++i) deltanet_b(&L48[i], Y, MAXB, Y + AOFF, NY_LIN, O, 0); double d = (now_ms() - t0) / 48; if (d < best) best = d; }
    double bc = 1e9; for (int rep = 0; rep < 5; ++rep) { t0 = now_ms(); for (int i = 0; i < 48; ++i) { static float qq[MAXB][NCONV]; for (int c = 0; c < NCONV; ++c) { float *st = L48[i].cst + c * 3; const float *k = conv + c * 4; for (int t = 0; t < MAXB; ++t) { float x = Y[(size_t)t * NY_LIN + c], a = k[0] * st[0] + k[1] * st[1] + k[2] * st[2] + k[3] * x; st[0] = st[1]; st[1] = st[2]; st[2] = x; qq[t][c] = silu(a); } } } double d = (now_ms() - t0) / 48; if (d < bc) bc = d; }
    printf("  DeltaNet over 48 cold layer states: %.2f ms per chunk-layer (of which serial conv %.2f ms) -> %.1f ms/token\n", best, bc, best * 48 / 4);
  }
  uint8_t *W = calloc((size_t)VH * (D / 128) * 18, 1); float x[MAXB * D], ab[MAXB * 2 * VH]; for (int i = 0; i < MAXB * D; ++i) x[i] = R1();
  t0 = now_ms(); for (int r = 0; r < 20; ++r) { q1_rows(W, VH, x, MAXB, ab, 2 * VH); q1_rows(W, VH, x, MAXB, ab + VH, 2 * VH); } double tq = (now_ms() - t0) / 20;
  printf("ctx %d, 4-token chunk, per layer: attention (%s/%s) %.2f ms | DeltaNet %.2f ms (1 token: %.2f) | alpha/beta %.3f ms\n", n, kv_name(g_ctk), kv_name(g_ctv), ta, td, t1, tq);
  printf("  -> per token over the model: attention %.1f ms (16 layers), DeltaNet %.1f ms + alpha/beta %.1f ms (48 layers)\n", ta * 16 / 4, td * 48 / 4, tq * 48 / 4);
  return 0;
}
static void quiet_log(enum ggml_log_level l, const char *t, void *u) { (void)u; if (l >= GGML_LOG_LEVEL_ERROR) fputs(t, stderr); }
// ---------------- model ----------------
static void *g_in[NL], *g_mlp[NL], *g_head[NHEAD_PROG], *g_in4[NL], *g_mlp4[NL]; static int g_pb = 4, g_pipe = 1, g_spec = 3; static void *g_head_p1[NHEAD_PROG];   // g_spec: drafted tokens per verify (0 = off)   // g_pb: prefill batch (4 = T=4 programs, 1 = token by token)
static Buf g_H4[2], g_Y4linv[2], g_Y4att, g_O4; static float g_ab4[MAXB][2 * VH], g_n4[MAXB][D];
static Buf g_h[2], g_ylinv[2], g_yatt, g_o, g_lg[NHEAD_PROG]; static int g_nv, g_head_n[NHEAD_PROG];
#define YLIN(i) (&g_ylinv[(i) & 1])                              /* DeltaNet inproj rows: two copies by layer parity (a fused program */
#define Y4LIN(i) (&g_Y4linv[(i) & 1])                            /* reads y(L) and writes y(L+1)) */
static double g_cpu_ms, g_att_ms, g_ab_ms; static int g_nl = NL; static const char *g_dbg;   // env BN_DUMP=dir: layer-0 x/y/o/h per token   // --layers N: run layers 0..N-1 only and dump the hidden state (debug)
static void dbg(const char *name, const float *x, int n) {
  if (!g_dbg) return; char p[1024]; snprintf(p, sizeof p, "%s/%s.f32", g_dbg, name); FILE *f = fopen(p, "ab"); if (f) { fwrite(x, 4, n, f); fclose(f); }
}
// ---- program layout. merged (default when $M/M<nn>/ exist): L00_in, then M<nn> = mlp(nn) + inproj(nn+1) for nn = 0..62 (outputs
// next h, next y [, T=4: pad]), then L63_mlp. Otherwise the per-layer L<nn>_in / L<nn>_mlp pairs.
static void *g_mg[NL], *g_mg4[NL]; static int g_merged; static Buf g_pad4;
// fused (default when $M/F<nn>/ exist, 2026-11-05): for DeltaNet layers F<nn> = DeltaNet recurrence(nn) + mlp(nn) + inproj(nn+1) in one
// program (scripts/bonsai_fused.py; DeltaNet ops bf16, FCs fp16; p1 = the merged program's weights in another order, T=4 shares it).
// Attention layers keep M<nn>. BN_FUSED=0 -> merged layout.
static void *g_fu[NL], *g_fu4[NL]; static int g_fused, g_hyb, g_sb; static Buf g_pad4b;
// g_hyb (default when every F<nn>/t4h_p0.bin exists; BN_HYBRID=0 -> off): T=4 on DeltaNet layers = chunked DeltaNet program ($M/dn/t4)
// then the MERGED T=4 program grafted onto the fused p1 (F<nn>/t4h_p0.bin, base t4_mg_*): no extra weights, fused T=1 decode unchanged.
// g_sb (default with g_hyb when every F<nn>/sb_p0.bin + dn/t4b exist; BN_SB=0 -> off): DeltaNet state I/O in bf16. Bit-exact vs f32
// state (the programs read RNE(S) and write bf16 S' == RNE(f32 S')), half the state dma-buf, fused T=1 2.70 vs 3.11 ms, DN T=4 0.73 vs 0.96.
static void npu_pre(int il, Buf *h, Buf *y, int t4) {            // inproj of layer il (merged: only layer 0; the rest comes from npu_post)
  if (g_merged && il > 0) return;
  npu_run(t4 ? g_in4[il] : g_in[il], &h, 1, y);
}
static void npu_post(int il, Buf *o, Buf *h, Buf *hn, Buf *ynext, int t4) {   // mlp of layer il (+ inproj of il+1 when merged)
  Buf *ins[2] = { o, h };
  if (g_merged && il < NL - 1) { Buf *outs[3] = { hn, ynext, &g_pad4 }; npu_run_io(t4 ? g_mg4[il] : g_mg[il], ins, 2, outs, t4 ? 3 : 2); }
  else npu_run(t4 ? g_mlp4[il] : g_mlp[il], ins, 2, hn);
}
// ---- DSpark drafter taps: l_out of the drafter's target layers, captured where the next layer reads its input
enum { NCAP = 5 };
static Dspark *g_ds; static int g_tapi[NL];                    // g_tapi[il] = capture slot of layer il's output, -1 if none
static float *g_feat4, *g_lnfeat[2], *g_feat1;                  // [rows][NCAP*D]
static void tap_capture(Buf *h, int il, int nb, float *dst) {   // h = input of layer il = l_out(il - 1)
  if (!g_ds || il < 1 || g_tapi[il - 1] < 0) return;
  INV(h->buf, "inval tap"); const int c = g_tapi[il - 1];
  for (int t = 0; t < nb; ++t) memcpy(dst + (size_t)t * NCAP * D + (size_t)c * D, h->host + (size_t)t * D, D * 4);
}
static Buf **ins_mlp(Buf *o, Buf *h) { static Buf *v[2]; v[0] = o; v[1] = h; return v; }
// ---- experimental: DeltaNet recurrence on the NPU (BN_NPU_DN=<program dir>, scripts/dn_step.py T=1, constants as inputs)
static void *g_dnprog4ab; static Buf g_dnAB[NL][2], g_abm[MAXB + 1], g_abo; static int g_abchk; static double g_abchk_err, g_abchk_rel; static long g_abchk_n;   // dn/t4c: alpha/beta in the program
static double g_dn_ms; static void *g_dnprog, *g_dnprog4; static Buf g_dnS[NL][2], g_dnC[NL][2], g_dnP[NL][4], g_dny1, g_dno1, g_dnYr, g_dnOr; static int g_dncur[NL], g_dncom[NL];
static void dn_npu(void *prog, int il, Buf *y, Buf *o) {      // one NPU DeltaNet step (T rows of y -> o), state ping-pongs
  const int c = g_dncur[il]; Buf *ins[7] = { y, &g_dnC[il][c], &g_dnS[il][c], &g_dnP[il][0], &g_dnP[il][1], &g_dnP[il][2], &g_dnP[il][3] }, *outs[3] = { o, &g_dnC[il][c ^ 1], &g_dnS[il][c ^ 1] };
  npu_run_io(prog, ins, 7, outs, 3); g_dncur[il] ^= 1;
}
// dn/t4c: the T=4 DeltaNet program also computes alpha/beta = RMSNorm(h) * attn_norm @ [ssm_alpha | ssm_beta] (fp16) from the layer
// input h, so the CPU does nothing for a full chunk; abm[nb] masks padding rows (alpha = beta = -30000); ab out [4,96] for verify saves
// input buffer of layer il: ping-pong; queued passes: embeddings alternate per pass, drafter taps have their own buffers (read at the end of
// the pass), a verify keeps every layer's h, y and alpha/beta (partial commit = rerun of the DeltaNet programs on them, no CPU copies)
static Buf g_H4e[2], g_H4tap[NCAP], g_h1tap[NCAP], g_Hv[NL + 1], g_Yv[NL], g_Yr[NL], g_abv[NL]; static int g_ep, g_vq, g_redo_n;
static void *g_dnprog4cm, *g_commit; static Buf g_cmK[NL], g_cmD[NL], g_cmC[NL], g_cmOn[MAXB], g_cmOff[MAXB];   // dn/t4d + dn/cm4: a partial commit is one rank-n update, not a rerun
#define ABV(i) (g_vq ? &g_abv[i] : &g_abo)
static Buf *hb4(int il) {
  if (!g_q) return &g_H4[il & 1];
  if (il == 0) return &g_H4e[g_ep]; if (g_vq) return &g_Hv[il];
  return g_ds && g_tapi[il - 1] >= 0 ? &g_H4tap[g_tapi[il - 1]] : &g_H4[il & 1];
}
static Buf *hb1(int il) { return g_q && il && g_ds && g_tapi[il - 1] >= 0 ? &g_h1tap[g_tapi[il - 1]] : &g_h[il & 1]; }
static void dn_npu_ab(void *prog, int il, Buf *y, Buf *h, int nb, Buf *o) {
  const int c = g_dncur[il];
  Buf *ins[11] = { y, &g_dnC[il][c], &g_dnS[il][c], &g_dnP[il][0], &g_dnP[il][1], &g_dnP[il][2], &g_dnP[il][3], h, &g_dnAB[il][0], &g_dnAB[il][1], &g_abm[nb] };
  Buf *outs[7] = { o, &g_dnC[il][c ^ 1], &g_dnS[il][c ^ 1], ABV(il), &g_cmK[il], &g_cmD[il], &g_cmC[il] }; const int cm = g_vq && g_commit;
  npu_run_io(cm ? g_dnprog4cm : prog, ins, 11, outs, cm ? 7 : 4); g_dncur[il] ^= 1;
}
// rows nb..3 of a T=4 chunk are padding: alpha/beta -> -30000 (decay exp(0) = 1, beta 0: the state does not move). The program
// still shifts them into the conv state, so rebuild that on the CPU: last 3 of [conv state before, qkv rows 0..nb-1].
static void dn_mask_rows(float *Y, int nb) {
  for (int t = nb; t < MAXB; ++t) for (int i = 0; i < 2 * VH; ++i) Y[(size_t)t * NY_LIN + AOFF + i] = -30000.0f;
}
static void dn_conv_fix(int il, const float *Y, int nb, int c_before) {
  Buf *cp = &g_dnC[il][c_before], *cn = &g_dnC[il][g_dncur[il]]; INV(cp->buf, "inval conv");
  for (int r = 0; r < 3; ++r) {                                  // sequence [cp0 cp1 cp2 x0 .. x(nb-1)]: row r of the result = seq[nb + r]
    const int k = nb + r; const float *src = k < 3 ? cp->host + (size_t)k * NCONV : Y + (size_t)(k - 3) * NY_LIN;
    memcpy(cn->host + (size_t)r * NCONV, src, NCONV * 4);
  }
  OK(Buffer_FlushCache(cn->buf), "flush conv");
}
static void redo_finish(void) {                                 // queued partial-commit redo: conv states, after the programs ran
  if (!g_redo_n) return;
  const int n = g_redo_n; g_redo_n = 0; double t0 = now_ms(); q_drain();
  for (int il = 0; il < NL; ++il) if (!is_attn(il)) { dn_conv_fix(il, g_Yr[il].host, n, g_dncom[il]); }
  extern double g_redo_ms_; g_redo_ms_ += now_ms() - t0;
}
double g_redo_ms_;
static void forward(int tok, int pos, float *logits) {
  redo_finish();
  int cur = 0; embed_in(tok, pos, g_h[0].host); OK(Buffer_FlushCache(g_h[0].buf), "flush h"); dbg("x", g_h[0].host, D);
  for (int il = 0; il < g_nl; ++il) {
    Buf *hin = hb1(il), *hout = hb1(il + 1), *y = is_attn(il) ? &g_yatt : YLIN(il), *ins[2] = { &g_o, hin };
    if (!g_q) tap_capture(hin, il, 1, g_feat1);
    npu_pre(il, hin, y, 0);
    if (g_fused && !is_attn(il)) {                               // fused DeltaNet + mlp + next inproj: one call, device buffers only
      const int c = g_dncur[il];
      Buf *ins[8] = { y, hin, &g_dnC[il][c], &g_dnS[il][c], &g_dnP[il][0], &g_dnP[il][1], &g_dnP[il][2], &g_dnP[il][3] };
      Buf *outs[4] = { hout, is_attn(il + 1) ? &g_yatt : YLIN(il + 1), &g_dnC[il][c ^ 1], &g_dnS[il][c ^ 1] };
      npu_run_io(g_fu[il], ins, 8, outs, 4); g_dncur[il] ^= 1; cur ^= 1; continue;
    }
    if (g_dnprog && !is_attn(il)) {                              // y -> NPU DeltaNet -> g_o -> next program, all on device buffers
      dn_npu(g_dnprog, il, y, &g_o);
      npu_post(il, &g_o, hin, hout, il + 1 < NL ? (is_attn(il + 1) ? &g_yatt : YLIN(il + 1)) : NULL, 0); cur ^= 1; continue;
    }
    INV(y->buf, "inval y");
    double t = now_ms();
    if (il == 0) dbg("y0", y->host, is_attn(il) ? NY_ATT : NY_LIN);
    if (is_attn(il)) attention_any(il, y->host, pos, 1, g_o.host); else deltanet(&g_lin[il], y->host, g_o.host);
    if (il == 0) dbg("o0", g_o.host, NO);
    double dt = now_ms() - t; g_cpu_ms += dt; if (is_attn(il)) g_att_ms += dt;
    OK(Buffer_FlushCache(g_o.buf), "flush o"); (void)ins;
    npu_post(il, &g_o, hin, hout, il + 1 < NL ? (is_attn(il + 1) ? &g_yatt : YLIN(il + 1)) : NULL, 0); cur ^= 1;
  }
  Buf *hf = &g_h[cur]; int off = 0;
  if (g_q && g_nl == NL) for (int j = 0; j < NHEAD_PROG; ++j) npu_run(g_head[j], &hf, 1, &g_lg[j]);
  if (g_q) for (int il = 1; il < g_nl; ++il) tap_capture(hb1(il), il, 1, g_feat1);
  if (g_nl < NL) { INV(hf->buf, "inval h"); memcpy(logits, hf->host, D * 4); return; }
  for (int j = 0; j < NHEAD_PROG; ++j) {
    if (!g_q) npu_run(g_head[j], &hf, 1, &g_lg[j]);
    INV(g_lg[j].buf, "inval logits");
    memcpy(logits + off, g_lg[j].host, g_head_n[j] * 4); off += g_head_n[j];
  }
}
// nb (<= 4) consecutive tokens at positions pos0.. through the T=4 programs; rows nb..3 are padding (copies of the last token).
// logits (if not NULL) = the last token's, from the M=1 head programs.
// mode 0: prefill (logits = last row via the M=1 head, if not NULL). mode 1: verify (DeltaNet writes the speculative copies, inproj
// rows + alpha/beta saved for a partial commit, T=4 heads -> g_L4[t] for every row). mode 2: prefill + T=4 heads for every row (dump).
static int g_pbase;                                             // prompt taps are kept for positions g_pbase .. (the drafter window)
static float *g_L4, *g_ysave[NL], *g_absave[NL]; static void *g_head4[NHEAD_PROG]; static Buf g_lg4[NHEAD_PROG];
static void head4_all(Buf *h, int nb) {
  int off = 0; if (g_q) for (int j = 0; j < NHEAD_PROG; ++j) npu_run(g_head4[j], &h, 1, &g_lg4[j]);
  for (int j = 0; j < NHEAD_PROG; ++j) {
    if (!g_q) npu_run(g_head4[j], &h, 1, &g_lg4[j]);
    INV(g_lg4[j].buf, "inval logits4");
    for (int t = 0; t < nb; ++t) memcpy(g_L4 + (size_t)t * g_nv + off, g_lg4[j].host + (size_t)t * g_head_n[j], g_head_n[j] * 4);
    off += g_head_n[j];
  }
}
static void forward4m(const int *tok, int pos0, int nb, float *logits, int mode) {
  redo_finish(); g_ep ^= 1; g_vq = g_q && mode == 1 && nb == MAXB && g_dnprog4ab && g_hyb;
  int cur = 0; Buf *he = hb4(0); for (int t = 0; t < MAXB; ++t) { const int k = t < nb ? t : nb - 1; embed_in(tok[k], pos0 + k, he->host + (size_t)t * D); }
  OK(Buffer_FlushCache(he->buf), "flush H4");
  for (int il = 0; il < NL; ++il) {
    Buf *hin = hb4(il), *hout = hb4(il + 1), *yn = il + 1 < NL ? (is_attn(il + 1) ? &g_Y4att : g_vq ? &g_Yv[il + 1] : Y4LIN(il + 1)) : NULL, *y = is_attn(il) ? &g_Y4att : g_vq ? &g_Yv[il] : Y4LIN(il), *ins[2] = { &g_O4, hin };
    if (!g_q) tap_capture(hin, il, nb, g_feat4);
    npu_pre(il, hin, y, 1);
    const int abp = g_dnprog4ab && !is_attn(il) && g_hyb;        // alpha/beta in the DeltaNet program: the CPU reads Y only for
    if (!abp || nb < MAXB || (mode == 1 && !g_vq)) INV(y->buf, "inval Y4");   // partial chunks / verify saves
    double t0 = now_ms();
    if (abp) {
      const int c0 = g_dncur[il]; g_dncom[il] = c0; double tn = now_ms(); dn_npu_ab(g_dnprog4ab, il, y, hin, nb, &g_O4); tn = now_ms() - tn; g_dn_ms += tn; t0 += tn;
      if (nb < MAXB) { dn_conv_fix(il, y->host, nb, c0); INV(g_O4.buf, "inval O4"); }
      if ((mode == 1 && !g_vq) || g_abchk) INV(g_abo.buf, "inval ab");
      if (mode == 1 && !g_vq) {                                  // saved rows for a partial-commit redo (dn/t4b reads alpha/beta from Y)
        memcpy(g_ysave[il], y->host, (size_t)nb * NY_LIN * 4); memcpy(g_absave[il], g_abo.host, (size_t)nb * 2 * VH * 4);
        for (int t = 0; t < nb; ++t) memcpy(g_ysave[il] + (size_t)t * NY_LIN + AOFF, g_abo.host + (size_t)t * 2 * VH, 2 * VH * 4);
      }
      if (g_abchk) {                                             // BN_AB_CHECK=1: CPU alpha/beta vs the program's
        Lin *l = &g_lin[il]; if (il) INV(hin->buf, "inval H4");
        for (int t = 0; t < nb; ++t) { memcpy(g_n4[t], hin->host + (size_t)t * D, D * 4); rmsnorm_w(g_n4[t], l->anorm, D); }
        q1_rows(l->wa, VH, g_n4[0], nb, g_ab4[0], 2 * VH); q1_rows(l->wb, VH, g_n4[0], nb, g_ab4[0] + VH, 2 * VH);
        for (int t = 0; t < nb; ++t) { double mx = 1e-30, e = 0;
          for (int i = 0; i < 2 * VH; ++i) { const double a = g_ab4[t][i], b = g_abo.host[(size_t)t * 2 * VH + i]; if (fabs(a) > mx) mx = fabs(a); if (fabs(a - b) > e) e = fabs(a - b); }
          if (e > g_abchk_err) g_abchk_err = e; if (e / mx > g_abchk_rel) g_abchk_rel = e / mx; g_abchk_n++; }
      }
      g_cpu_ms += now_ms() - t0;
      if (nb < MAXB) { for (int t = nb; t < MAXB; ++t) memcpy(g_O4.host + (size_t)t * NO, g_O4.host + (size_t)(nb - 1) * NO, NO * 4); OK(Buffer_FlushCache(g_O4.buf), "flush O4"); }
      (void)ins; npu_post(il, &g_O4, hin, hout, yn, 1); cur ^= 1; continue;
    }
    if (is_attn(il)) { attention_any(il, y->host, pos0, nb, g_O4.host); g_att_ms += now_ms() - t0; }
    else {                                                       // alpha/beta on the CPU (the T=4 program's 96 alpha/beta columns are not valid)
      Lin *l = &g_lin[il]; if (il) INV(hin->buf, "inval H4");
      for (int t = 0; t < nb; ++t) { memcpy(g_n4[t], hin->host + (size_t)t * D, D * 4); rmsnorm_w(g_n4[t], l->anorm, D); }
      q1_rows(l->wa, VH, g_n4[0], nb, g_ab4[0], 2 * VH); q1_rows(l->wb, VH, g_n4[0], nb, g_ab4[0] + VH, 2 * VH); g_ab_ms += now_ms() - t0;
      if (g_fused && !g_hyb) {                                   // fused DeltaNet + mlp + next inproj (alpha/beta from the CPU into Y)
        for (int t = 0; t < nb; ++t) memcpy(y->host + (size_t)t * NY_LIN + AOFF, g_ab4[t], 2 * VH * 4);
        dn_mask_rows(y->host, nb); OK(Buffer_FlushCache(y->buf), "flush Y4");
        const int c0 = g_dncur[il]; g_dncom[il] = c0;
        Buf *ins[8] = { y, hin, &g_dnC[il][c0], &g_dnS[il][c0], &g_dnP[il][0], &g_dnP[il][1], &g_dnP[il][2], &g_dnP[il][3] };
        Buf *outs[6] = { &g_H4[cur ^ 1], is_attn(il + 1) ? &g_Y4att : Y4LIN(il + 1), &g_dnC[il][c0 ^ 1], &g_dnS[il][c0 ^ 1], &g_pad4, &g_pad4b };
        double tn = now_ms(); npu_run_io(g_fu4[il], ins, 8, outs, 6); tn = now_ms() - tn; g_dn_ms += tn; t0 += tn; g_dncur[il] ^= 1;   // NPU time is not host time
        if (nb < MAXB) dn_conv_fix(il, y->host, nb, c0);
        if (mode == 1) { memcpy(g_ysave[il], y->host, (size_t)nb * NY_LIN * 4); memcpy(g_absave[il], g_ab4[0], (size_t)nb * 2 * VH * 4); }
        g_cpu_ms += now_ms() - t0; cur ^= 1; continue;
      }
      if (g_dnprog4) {                                           // recurrence on the NPU (alpha/beta from the CPU into Y; padding rows masked)
        for (int t = 0; t < nb; ++t) memcpy(y->host + (size_t)t * NY_LIN + AOFF, g_ab4[t], 2 * VH * 4);
        dn_mask_rows(y->host, nb); OK(Buffer_FlushCache(y->buf), "flush Y4");
        const int c0 = g_dncur[il]; g_dncom[il] = c0; double tn = now_ms(); dn_npu(g_dnprog4, il, y, &g_O4); tn = now_ms() - tn; g_dn_ms += tn; t0 += tn;
        if (nb < MAXB) { dn_conv_fix(il, y->host, nb, c0); INV(g_O4.buf, "inval O4"); }
      } else
      deltanet_b(l, y->host, nb, g_ab4[0], 2 * VH, g_O4.host, mode == 1);
      if (mode == 1) { memcpy(g_ysave[il], y->host, (size_t)nb * NY_LIN * 4); memcpy(g_absave[il], g_ab4[0], (size_t)nb * 2 * VH * 4); }
    }
    for (int t = nb; t < MAXB; ++t) memcpy(g_O4.host + (size_t)t * NO, g_O4.host + (size_t)(nb - 1) * NO, NO * 4);
    g_cpu_ms += now_ms() - t0;
    OK(Buffer_FlushCache(g_O4.buf), "flush O4");
    (void)ins; npu_post(il, &g_O4, hin, hout, yn, 1); cur ^= 1;
  }
  if (mode) head4_all(hb4(NL), nb);
  if (g_q && g_ds && (mode || pos0 + nb > g_pbase)) for (int il = 1; il < NL; ++il) tap_capture(hb4(il), il, nb, g_feat4);
  if (mode || !logits) return;
  INV(g_H4[cur].buf, "inval H4"); memcpy(g_h[0].host, g_H4[cur].host + (size_t)(nb - 1) * D, D * 4);
  OK(Buffer_FlushCache(g_h[0].buf), "flush h"); int off = 0; Buf *h0 = &g_h[0];
  for (int j = 0; j < NHEAD_PROG; ++j) {
    npu_run(g_head[j], &h0, 1, &g_lg[j]); INV(g_lg[j].buf, "inval logits");
    memcpy(logits + off, g_lg[j].host, g_head_n[j] * 4); off += g_head_n[j];
  }
}
static void forward4(const int *tok, int pos0, int nb, float *logits) { forward4m(tok, pos0, nb, logits, 0); }
// commit the first n rows of the last verify: n == rows verified -> swap in the speculative copies; else redo n rows from the
// committed state (CPU only, from the saved inproj rows) and swap
static double g_redo_ms;
static void spec_commit(int n, int nverified) {
  double t0 = now_ms(); static float Oscratch[MAXB * NO];
  static int rmode = -1; if (rmode < 0) rmode = getenv("BN_REDO") ? atoi(getenv("BN_REDO")) : 0;   // 1 = old redo (dn/t4b, rows from the CPU), 2 = both + compare
  if (g_vq && rmode && n < nverified) {
    for (int il = 0; il < NL; ++il) if (!is_attn(il)) {
      INV(g_Yv[il].buf, "inval Yv"); INV(g_abv[il].buf, "inval abv"); memcpy(g_ysave[il], g_Yv[il].host, (size_t)nverified * NY_LIN * 4);
      for (int t = 0; t < nverified; ++t) memcpy(g_ysave[il] + (size_t)t * NY_LIN + AOFF, g_abv[il].host + (size_t)t * 2 * VH, 2 * VH * 4);
      if (rmode == 2) {
        const size_t ns = (size_t)VH * HD * HD; static uint16_t *A; if (!A) A = malloc(ns * 2); static float Oa[MAXB * NO];
        g_vq = 0; g_dncur[il] = g_dncom[il]; dn_npu_ab(g_dnprog4ab, il, &g_Yv[il], il ? &g_Hv[il] : &g_H4e[g_ep], n, &g_dnOr);
        INV(g_dnS[il][g_dncur[il]].buf, "S"); memcpy(A, g_dnS[il][g_dncur[il]].host, ns * 2); INV(g_dnOr.buf, "O"); memcpy(Oa, g_dnOr.host, sizeof Oa);
        g_dncur[il] = g_dncom[il]; float *Y = g_dnYr.host; for (int t = 0; t < MAXB; ++t) memcpy(Y + (size_t)t * NY_LIN, g_ysave[il] + (size_t)(t < n ? t : n - 1) * NY_LIN, NY_LIN * 4);
        dn_mask_rows(Y, n); OK(Buffer_FlushCache(g_dnYr.buf), "flush Yr"); dn_npu(g_dnprog4, il, &g_dnYr, &g_dnOr); INV(g_dnS[il][g_dncur[il]].buf, "S"); INV(g_dnOr.buf, "O");
        const uint16_t *Bs = (const uint16_t *)g_dnS[il][g_dncur[il]].host; double e = 0, r = 0, eo = 0, ro = 0;
        for (size_t i = 0; i < ns; ++i) { uint32_t ua = (uint32_t)A[i] << 16, ub = (uint32_t)Bs[i] << 16; float fa, fb; memcpy(&fa, &ua, 4); memcpy(&fb, &ub, 4); e += (double)(fa - fb) * (fa - fb); r += (double)fb * fb; }
        for (int i = 0; i < n * NO; ++i) { double d = Oa[i] - g_dnOr.host[i]; eo += d * d; ro += (double)g_dnOr.host[i] * g_dnOr.host[i]; }
        static int cnt; if (cnt++ < 96 || il == 0) fprintf(stderr, "[redo cmp] L%02d n %d: state rel diff %.2e, outputs rel diff %.2e\n", il, n, sqrt(e / (r + 1e-30)), sqrt(eo / (ro + 1e-30)));
        g_dncur[il] = g_dncom[il]; g_vq = 1;
      }
    }
    g_vq = 0;                                                    // falls through to the old redo
  }
  if (g_vq) {                                                    // queued: rerun the DeltaNet programs from the committed state, rows >= n masked
    if (n < nverified && g_commit) {                             // S' = P_n S + sum dl k^T from the verify's own factors; it already swapped to its buffer
      for (int il = 0; il < NL; ++il) if (!is_attn(il)) {
        const int c0 = g_dncom[il]; Buf *ins[6] = { &g_dnS[il][c0], &g_cmK[il], &g_cmD[il], &g_cmC[il], &g_cmOn[n], &g_cmOff[n] }, *o1[1] = { &g_dnS[il][c0 ^ 1] };
        npu_run_io(g_commit, ins, 6, o1, 1);
      }
      for (int il = 0; il < NL; ++il) if (!is_attn(il)) {        // conv state (not touched by the commit program) while the NPU works
        const int c0 = g_dncom[il]; Buf *cp = &g_dnC[il][c0], *cn = &g_dnC[il][c0 ^ 1]; OK(Buffer_InvalidateCache(cp->buf), "inval conv"); OK(Buffer_InvalidateCache(g_Yv[il].buf), "inval Yv");
        for (int r = 0; r < 3; ++r) { const int k = n + r; memcpy(cn->host + (size_t)r * NCONV, k < 3 ? cp->host + (size_t)k * NCONV : g_Yv[il].host + (size_t)(k - 3) * NY_LIN, NCONV * 4); }
        OK(Buffer_FlushCache(cn->buf), "flush conv");
      }
    } else if (n < nverified) {
      // same math as the waiting version (dn/t4b, saved alpha/beta in Y): text identical. dn/t4c with a row mask changes near-ties.
      // The verify is fully drained here, so its buffers can be read while the redo programs of earlier layers already run.
      for (int il = 0; il < NL; ++il) if (!is_attn(il)) {
        OK(Buffer_InvalidateCache(g_Yv[il].buf), "inval Yv"); OK(Buffer_InvalidateCache(g_abv[il].buf), "inval abv");
        float *Y = g_Yr[il].host; const float *V = g_Yv[il].host, *ab = g_abv[il].host;
        for (int t = 0; t < MAXB; ++t) { const int r = t < n ? t : n - 1; memcpy(Y + (size_t)t * NY_LIN, V + (size_t)r * NY_LIN, AOFF * 4); memcpy(Y + (size_t)t * NY_LIN + AOFF, ab + (size_t)r * 2 * VH, 2 * VH * 4); }
        dn_mask_rows(Y, n); OK(Buffer_FlushCache(g_Yr[il].buf), "flush Yr");
        g_dncur[il] = g_dncom[il]; dn_npu(g_dnprog4, il, &g_Yr[il], &g_dnOr);
      }
      g_redo_n = n;
    }
    g_vq = 0; g_redo_ms += now_ms() - t0; return;
  }
  if (g_dnprog4) {                                               // NPU DeltaNet: the verify already advanced the state to its other buffer
    if (n < nverified) for (int il = 0; il < NL; ++il) if (!is_attn(il)) {   // partial: redo n rows from the committed state (rows >= n masked)
      g_dncur[il] = g_dncom[il]; float *Y = g_dnYr.host;
      for (int t = 0; t < MAXB; ++t) memcpy(Y + (size_t)t * NY_LIN, g_ysave[il] + (size_t)(t < n ? t : n - 1) * NY_LIN, NY_LIN * 4);
      dn_mask_rows(Y, n); OK(Buffer_FlushCache(g_dnYr.buf), "flush Yr");
      const int c0 = g_dncur[il]; dn_npu(g_dnprog4, il, &g_dnYr, &g_dnOr); dn_conv_fix(il, Y, n, c0);
    }
    if (n < nverified) g_redo_ms += now_ms() - t0;
    return;
  }
  for (int il = 0; il < NL; ++il) {
    if (is_attn(il)) continue;
    Lin *l = &g_lin[il];
    if (n < nverified) deltanet_b(l, g_ysave[il], n, g_absave[il], 2 * VH, Oscratch, 1);
    float *t = l->S; l->S = l->Sn; l->Sn = t; t = l->cst; l->cst = l->cstn; l->cstn = t;
  }
  if (n < nverified) g_redo_ms += now_ms() - t0;
}
// DSpark round: trunk (CPU) -> shared LM head (NPU T=4 head; it applies the TARGET output_norm, so feed rows / w_t and rescale
// the logits by rms(rows / w_t)) -> Markov chain -> nd draft tokens
static Buf g_dh; static const float *g_wt_onorm; static double g_dtrunk_ms, g_dhead_ms, g_dmark_ms, g_dctx_ms; static int g_dwin = 512;
static float *g_pfeat;                      // prompt taps for positions g_pbase .. (the drafter window)
// NPU drafter (2 graphs): $M/dspark/ctx = taps F [4,25600] -> fc -> RMSNorm -> raw k|v for 6 layers [4,6144];
// $M/dspark/trunk{0,1,2} = layers 0-1, 2-3, 4-5 (a 6- or 3-layer program needs more compile RAM than the phone has free) with attention in-graph over the 512-slot context ring (K/V inputs, slot = pos % 512, mask
// marks filled slots) + the 4 block rows -> RMSNorm(output_norm) rows [4,5120]. Weights: Q4_1 re-quantized to INT4 g128 (sb8).
// The CPU keeps the embedding/log-SNR rows, k head-norm + rope at ingest, the rope tables and the Markov chain.
enum { DSW = 512, DSL = 6, DSKV = 512, DSP = 3, DSLP = DSL / DSP };
static void *g_dsp_tr[DSP], *g_dsp_ctx; static Buf g_dsK[DSL], g_dsV[DSL], g_dsX, g_dsCos, g_dsSin, g_dsMask, g_dsY, g_dsYa, g_dsYb, g_dsF, g_dsKV;
static int g_ds_npu, g_ds_lo, g_ds_hi;
// Markov step on the NPU ($M/dspark/markov, scripts/mk_npu.py): inputs A[prev] [1,256], sel [1,4] = rsc[k] onehot(k), the T=4
// head's 4 output buffers (zero-copy) -> argmax_{v != mask}(sel . L[:,v] + B[v] . a) as int32 (element 0 of 16)
static void *g_mk_prog; static Buf g_mkA, g_mkSel, g_mkOut;
static void dsn_init(const char *md) {
  char d[1024], p0[1024], p1[1024], p2[1024];
  for (int k = 0; k <= DSP; ++k) {
    char nm[16]; if (k) snprintf(nm, sizeof nm, "trunk%d", k - 1); else strcpy(nm, "ctx");
    snprintf(d, sizeof d, "%s/dspark/%s/desc.bin", md, nm); snprintf(p0, sizeof p0, "%s/dspark/%s/p0.bin", md, nm);
    snprintf(p1, sizeof p1, "%s/dspark/%s/p1.bin", md, nm); snprintf(p2, sizeof p2, "%s/dspark/%s/p2.bin", md, nm);
    void *gr = prog_reg(d, d, p0, p1, file_exists(p2) ? p2 : "/nonexistent", NULL, NULL, NULL); if (k) g_dsp_tr[k - 1] = gr; else g_dsp_ctx = gr;
  }
  for (int l = 0; l < DSL; ++l) { g_dsK[l] = buf_new((size_t)DSW * DSKV * 4, NULL); g_dsV[l] = buf_new((size_t)DSW * DSKV * 4, NULL); }
  g_dsX = buf_new((size_t)MAXB * D * 4, NULL); g_dsCos = buf_new(MAXB * 64 * 4, NULL); g_dsSin = buf_new(MAXB * 64 * 4, NULL);
  g_dsMask = buf_new((size_t)40 * DSW * 4, NULL); g_dsY = buf_new((size_t)MAXB * D * 4, NULL); g_dsYa = buf_new((size_t)MAXB * D * 4, NULL); g_dsYb = buf_new((size_t)MAXB * D * 4, NULL);
  g_dsF = buf_new((size_t)MAXB * NCAP * D * 4, NULL); g_dsKV = buf_new((size_t)MAXB * DSL * 2 * DSKV * 4, NULL);
  for (int i = 0; i < 40 * DSW; ++i) g_dsMask.host[i] = -30000.0f;
  OK(Buffer_FlushCache(g_dsMask.buf), "flush dsmask"); g_ds_npu = 1;
  snprintf(d, sizeof d, "%s/dspark/markov/desc.bin", md); snprintf(p0, sizeof p0, "%s/dspark/markov/p0.bin", md);
  snprintf(p1, sizeof p1, "%s/dspark/markov/p1.bin", md); snprintf(p2, sizeof p2, "%s/dspark/markov/p2.bin", md);
  if (file_exists(p1) && !(getenv("BN_MK_NPU") && !atoi(getenv("BN_MK_NPU")))) {
    g_mk_prog = prog_reg(d, d, p0, p1, file_exists(p2) ? p2 : "/nonexistent", NULL, NULL, NULL);
    g_mkA = buf_new(256 * 4, NULL); g_mkSel = buf_new(4 * 4, NULL); g_mkOut = buf_new(16 * 4, NULL);
  }
}
static void dsn_reset(int pos) {
  for (int i = 0; i < 40 * DSW; ++i) g_dsMask.host[i] = -30000.0f;
  OK(Buffer_FlushCache(g_dsMask.buf), "flush dsmask"); g_ds_lo = g_ds_hi = pos;
}
static void dsn_ctx(const float *F, int n, int pos0) {          // = dspark_add_ctx on the NPU (+ CPU k norm/rope, ring writes)
  if (pos0 != g_ds_hi) dsn_reset(pos0);
  if (n > DSW) { F += (size_t)(n - DSW) * NCAP * D; pos0 += n - DSW; n = DSW; dsn_reset(pos0); }
  for (int i = 0; i < n; i += MAXB) {
    const int m = n - i < MAXB ? n - i : MAXB;
    memcpy(g_dsF.host, F + (size_t)i * NCAP * D, sizeof(float) * m * NCAP * D);
    if (m < MAXB) memset(g_dsF.host + (size_t)m * NCAP * D, 0, sizeof(float) * (MAXB - m) * NCAP * D);
    OK(Buffer_FlushCache(g_dsF.buf), "flush dsF"); Buf *in1[1] = { &g_dsF }, *o1[1] = { &g_dsKV }; npu_run_io(g_dsp_ctx, in1, 1, o1, 1);
    INV(g_dsKV.buf, "inval dsKV");
    for (int r = 0; r < m; ++r) {
      const int pos = pos0 + i + r, slot = pos % DSW; const float *row = g_dsKV.host + (size_t)r * DSL * 2 * DSKV;
      for (int l = 0; l < DSL; ++l) {
        float *kd = g_dsK[l].host + (size_t)slot * DSKV, *vd = g_dsV[l].host + (size_t)slot * DSKV;
        memcpy(kd, row + (size_t)l * 2 * DSKV, DSKV * 4); dspark_k_post(g_ds, l, kd, pos); memcpy(vd, row + (size_t)l * 2 * DSKV + DSKV, DSKV * 4);
        dcclean(kd, DSKV * 4); dcclean(vd, DSKV * 4);
      }
      for (int q = 0; q < 40; ++q) g_dsMask.host[(size_t)q * DSW + slot] = 0.0f;
    }
  }
  OK(Buffer_FlushCache(g_dsMask.buf), "flush dsmask");
  g_ds_hi = pos0 + n; if (g_ds_hi - g_ds_lo > DSW) g_ds_lo = g_ds_hi - DSW;
}
static void dsn_trunk(int anchor, int start, float *rows) {     // = dspark_trunk on the NPU
  if (start != g_ds_hi) fprintf(stderr, "dspark npu: anchor at %d but cache ends at %d\n", start, g_ds_hi);
  dspark_block_input(g_ds, anchor, g_dsX.host); const float base = dspark_rope_base(g_ds);
  for (int r = 0; r < MAXB; ++r) for (int i = 0; i < 64; ++i) { const double th = (double)(start + r) * pow(base, -2.0 * i / 128); g_dsCos.host[r * 64 + i] = (float)cos(th); g_dsSin.host[r * 64 + i] = (float)sin(th); }
  OK(Buffer_FlushCache(g_dsX.buf), "flush dsX"); OK(Buffer_FlushCache(g_dsCos.buf), "flush dscos"); OK(Buffer_FlushCache(g_dsSin.buf), "flush dssin");
  __asm__ volatile("dsb sy" ::: "memory");
  Buf *chain[DSP + 1] = { &g_dsX, &g_dsYa, &g_dsYb, &g_dsY };     // x -> Ya -> Yb -> Y, chained on the device buffers
  for (int p = 0; p < DSP; ++p) {
    Buf *ins[4 + 2 * DSLP] = { chain[p], &g_dsCos, &g_dsSin, &g_dsMask }, *o1[1] = { chain[p + 1] };
    for (int l = 0; l < DSLP; ++l) { ins[4 + 2 * l] = &g_dsK[DSLP * p + l]; ins[5 + 2 * l] = &g_dsV[DSLP * p + l]; }
    npu_run_io(g_dsp_tr[p], ins, 4 + 2 * DSLP, o1, 1);
  }
  INV(g_dsY.buf, "inval dsY"); memcpy(rows, g_dsY.host, sizeof(float) * MAXB * D);
}
void dspark_markov_biases(const Dspark *d, const int *v, int n, const float *a, float *y);
#include "draft_pick.inc"
static int ds_draft(int anchor, int pos, int *d, int nd) {
  static float rows[MAXB * D]; float rsc[MAXB]; double t0 = now_ms();
  if (g_ds_npu) dsn_trunk(anchor, pos, rows); else dspark_trunk(g_ds, anchor, pos, rows); double t1 = now_ms();
  if (g_ds_npu && getenv("BN_DS_CMP")) {                        // debug: CPU trunk on its own cache (kept in step by ds_ctx) vs NPU rows
    static float cr[MAXB * D]; dspark_trunk(g_ds, anchor, pos, cr); fprintf(stderr, "[ds cmp] pos %d rows cos", pos);
    for (int r = 0; r < MAXB; ++r) { double a = 0, b = 0, c = 0; for (int i = 0; i < D; ++i) { a += (double)rows[r * D + i] * cr[r * D + i]; b += (double)rows[r * D + i] * rows[r * D + i]; c += (double)cr[r * D + i] * cr[r * D + i]; } fprintf(stderr, " %.5f", a / sqrt(b * c + 1e-30)); }
    fprintf(stderr, "\n"); t1 = now_ms();
  }
  for (int r = 0; r < MAXB; ++r) {
    float *x = g_dh.host + (size_t)r * D, ss = 0;
    for (int i = 0; i < D; ++i) { x[i] = rows[(size_t)r * D + i] / g_wt_onorm[i]; ss += x[i] * x[i]; }
    g_ds_rsc[r] = rsc[r] = sqrtf(ss / D + EPS);
  }
  OK(Buffer_FlushCache(g_dh.buf), "flush dh");
  if (g_mk_prog && !getenv("BN_DS_CMP")) {                       // all on the NPU: head -> Markov steps on the head's buffers
    Buf *h = &g_dh; for (int j = 0; j < NHEAD_PROG; ++j) npu_run(g_head4[j], &h, 1, &g_lg4[j]);
    double t2 = now_ms(); int prev = anchor, pp = anchor;
    for (int k = 0; k < nd; ++k) {
      dspark_markov_a(g_ds, prev, g_mkA.host); for (int r = 0; r < 4; ++r) g_mkSel.host[r] = r == k ? rsc[k] : 0.0f;
      OK(Buffer_FlushCache(g_mkA.buf), "flush mkA"); OK(Buffer_FlushCache(g_mkSel.buf), "flush mksel");
      Buf *ins[6] = { &g_mkA, &g_mkSel, &g_lg4[0], &g_lg4[1], &g_lg4[2], &g_lg4[3] }, *o1[1] = { &g_mkOut };
      npu_run_io(g_mk_prog, ins, 6, o1, 1); if (k && g_ad == 1) { g_ad_p[k - 1] = conf_row(k - 1, pp, d[k - 1]); pp = d[k - 1]; }   // while step k runs
      INV(g_mkOut.buf, "inval mk"); prev = d[k] = ((const int32_t *)g_mkOut.host)[0];
      if (!k && g_ad == 1) for (int j = 0; j < NHEAD_PROG; ++j) INV(g_lg4[j].buf, "inval conf");
    }
    if (nd && g_ad == 1) g_ad_p[nd - 1] = conf_row(nd - 1, pp, d[nd - 1]);
    g_dtrunk_ms += t1 - t0; g_dhead_ms += t2 - t1; g_dmark_ms += now_ms() - t2; return nd;
  }
  head4_all(&g_dh, MAXB);
  for (int r = 0; r < nd; ++r) { float *lg = g_L4 + (size_t)r * g_nv; for (int i = 0; i < g_nv; ++i) lg[i] *= rsc[r]; }
  double t2 = now_ms(); dspark_markov(g_ds, g_L4, anchor, nd, d);
  g_dtrunk_ms += t1 - t0; g_dhead_ms += t2 - t1; g_dmark_ms += now_ms() - t2; return nd;
}
static void ds_ctx(const float *F, int n, int pos0) { double t = now_ms(); if (g_ds_npu) dsn_ctx(F, n, pos0); if (!g_ds_npu || getenv("BN_DS_CMP")) dspark_add_ctx(g_ds, F, n, pos0); g_dctx_ms += now_ms() - t; }
static void pfeat_store(const float *F, int n, int pos0) {      // keep prompt taps for positions >= g_pbase
  if (!g_ds) return;
  for (int t = 0; t < n; ++t) if (pos0 + t >= g_pbase) memcpy(g_pfeat + (size_t)(pos0 + t - g_pbase) * NCAP * D, F + (size_t)t * NCAP * D, sizeof(float) * NCAP * D);
}
// prompt-lookup drafter: the most recent earlier occurrence of the last ng tokens (ng = 3, then 2) -> the tokens that followed it
static int draft_ngram(const int *h, int n, int *out, int maxd) {
  for (int ng = 3; ng >= 2; --ng) {
    if (n < ng + 1) continue;
    const int *suf = h + n - ng; if (suf[0] < 0 || suf[1] < 0) continue;   // -1 = picture row
    for (int i = n - ng - 1; i >= 0; --i) {
      if (h[i] != suf[0] || memcmp(h + i, suf, ng * sizeof(int))) continue;
      int k = 0; while (k < maxd && i + ng + k < n && h[i + ng + k] >= 0) { out[k] = h[i + ng + k]; ++k; }
      if (k) return k;
    }
  }
  return 0;
}
// ---- two-chunk pipeline: the NPU (driven by a helper thread, strictly in order) works on one chunk while the CPU does the other
// NPU order per layer L:  [mlp_B(L-1), in_B(L)] || CPU_A(L);  [mlp_A(L), in_A(L+1)] || CPU_B(L)
typedef struct { Buf H[2], Ylin, Yatt, O; int cur, pos0, nb; } Lane;
static Lane g_ln[2];
typedef struct { void *g; Buf *in[2]; int nin; Buf *out[3]; int nout; } Job;
static Job g_jobs[3]; static int g_njobs, g_jobs_posted; static pthread_mutex_t g_jm = PTHREAD_MUTEX_INITIALIZER; static pthread_cond_t g_jc = PTHREAD_COND_INITIALIZER;
static void *npu_worker(void *u) {
  (void)u; t_worker = 1; cpu_set_t set; CPU_ZERO(&set); CPU_SET(0, &set); CPU_SET(1, &set); sched_setaffinity(0, sizeof set, &set);   // it only waits: little cores
  for (;;) {
    pthread_mutex_lock(&g_jm); while (!g_jobs_posted) pthread_cond_wait(&g_jc, &g_jm); pthread_mutex_unlock(&g_jm);
    for (int i = 0; i < g_njobs; ++i) npu_run_io(g_jobs[i].g, g_jobs[i].in, g_jobs[i].nin, g_jobs[i].out, g_jobs[i].nout);
    pthread_mutex_lock(&g_jm); g_jobs_posted = 0; pthread_cond_broadcast(&g_jc); pthread_mutex_unlock(&g_jm);
  }
  return NULL;
}
static void jobs_post(void) { pthread_mutex_lock(&g_jm); g_jobs_posted = 1; pthread_cond_broadcast(&g_jc); pthread_mutex_unlock(&g_jm); }
static void jobs_join(void) { double t = now_ms(); pthread_mutex_lock(&g_jm); while (g_jobs_posted) pthread_cond_wait(&g_jc, &g_jm); pthread_mutex_unlock(&g_jm); g_wait_ms += now_ms() - t; g_njobs = 0; }
static void job_add(void *g, Buf *a, Buf *b, Buf *out) { Job *j = &g_jobs[g_njobs++]; j->g = g; j->in[0] = a; j->in[1] = b; j->nin = b ? 2 : 1; j->out[0] = out; j->nout = 1; }
static void job_post(int il, Buf *o, Buf *h, Buf *hn, Buf *ynext) {   // npu_post as a queued job (T=4)
  if (g_merged && il < NL - 1) { Job *j = &g_jobs[g_njobs++]; j->g = g_mg4[il]; j->in[0] = o; j->in[1] = h; j->nin = 2; j->out[0] = hn; j->out[1] = ynext; j->out[2] = &g_pad4; j->nout = 3; }
  else job_add(g_mlp4[il], o, h, hn);
}
static Buf *lane_y(Lane *x, int il) { return is_attn(il) ? &x->Yatt : &x->Ylin; }
static void cpu_step(Lane *x, int il) {                          // layer il of lane x, after its inproj ran
  tap_capture(&x->H[x->cur], il, x->nb, g_lnfeat[x - g_ln]);
  double t0 = now_ms(); Buf *y = lane_y(x, il); INV(y->buf, "inval Y");
  if (is_attn(il)) { attention_any(il, y->host, x->pos0, x->nb, x->O.host); g_att_ms += now_ms() - t0; }
  else {
    Lin *l = &g_lin[il]; Buf *h = &x->H[x->cur]; INV(h->buf, "inval H");
    for (int t = 0; t < x->nb; ++t) { memcpy(g_n4[t], h->host + (size_t)t * D, D * 4); rmsnorm_w(g_n4[t], l->anorm, D); }
    q1_rows(l->wa, VH, g_n4[0], x->nb, g_ab4[0], 2 * VH); q1_rows(l->wb, VH, g_n4[0], x->nb, g_ab4[0] + VH, 2 * VH); g_ab_ms += now_ms() - t0;
    deltanet_b(l, y->host, x->nb, g_ab4[0], 2 * VH, x->O.host, 0);
  }
  for (int t = x->nb; t < MAXB; ++t) memcpy(x->O.host + (size_t)t * NO, x->O.host + (size_t)(x->nb - 1) * NO, NO * 4);
  OK(Buffer_FlushCache(x->O.buf), "flush O"); g_cpu_ms += now_ms() - t0;
}
static void lane_embed(Lane *x, const int *tok) {
  for (int t = 0; t < MAXB; ++t) embed_row(tok[t < x->nb ? t : x->nb - 1], x->H[0].host + (size_t)t * D);
  OK(Buffer_FlushCache(x->H[0].buf), "flush H"); x->cur = 0;
}
static void head_last(Lane *x, float *logits) {
  INV(x->H[x->cur].buf, "inval H"); memcpy(g_h[0].host, x->H[x->cur].host + (size_t)(x->nb - 1) * D, D * 4);
  OK(Buffer_FlushCache(g_h[0].buf), "flush h"); int off = 0; Buf *h0 = &g_h[0];
  for (int j = 0; j < NHEAD_PROG; ++j) {
    npu_run(g_head[j], &h0, 1, &g_lg[j]); INV(g_lg[j].buf, "inval logits");
    memcpy(logits + off, g_lg[j].host, g_head_n[j] * 4); off += g_head_n[j];
  }
}
// tokens pos0 .. pos0+4+nbB-1 as two lanes (A = 4 tokens, B = nbB tokens)
static void forward_pair(const int *tok, int pos0, int nbB, float *logits) {
  Lane *A = &g_ln[0], *B = &g_ln[1]; A->pos0 = pos0; A->nb = MAXB; B->pos0 = pos0 + MAXB; B->nb = nbB;
  lane_embed(A, tok); lane_embed(B, tok + MAXB);
  job_add(g_in4[0], &A->H[0], NULL, lane_y(A, 0)); jobs_post(); jobs_join();
  for (int il = 0; il < NL; ++il) {
    if (il > 0) { job_post(il - 1, &B->O, &B->H[B->cur], &B->H[B->cur ^ 1], lane_y(B, il)); B->cur ^= 1; }
    if (!g_merged || il == 0) job_add(g_in4[il], &B->H[B->cur], NULL, lane_y(B, il));
    jobs_post(); cpu_step(A, il); jobs_join();
    job_post(il, &A->O, &A->H[A->cur], &A->H[A->cur ^ 1], il + 1 < NL ? lane_y(A, il + 1) : NULL); A->cur ^= 1;
    if (!g_merged && il + 1 < NL) job_add(g_in4[il + 1], &A->H[A->cur], NULL, lane_y(A, il + 1));
    jobs_post(); cpu_step(B, il); jobs_join();
  }
  job_post(NL - 1, &B->O, &B->H[B->cur], &B->H[B->cur ^ 1], NULL); B->cur ^= 1; jobs_post(); jobs_join();
  if (logits) head_last(B, logits);
}
static float g_topp = 1;                                       // nucleus cut on the top-k set (server: top_p)
static int sample(const float *lg, int n, float temp, int topk, unsigned *seed) {
  int best = 0; for (int i = 1; i < n; ++i) if (lg[i] > lg[best]) best = i;
  if (temp <= 0) return best;
  static int idx[256]; static float pr[256]; int k = topk < 1 ? 1 : topk > 256 ? 256 : topk, m = 0;
  for (int i = 0; i < n; ++i) {                                  // top-k by insertion
    if (m < k || lg[i] > lg[idx[m - 1]]) {
      int p = m < k ? m++ : k - 1; while (p > 0 && lg[idx[p - 1]] < lg[i]) { idx[p] = idx[p - 1]; --p; } idx[p] = i;
    }
  }
  float s = 0; for (int i = 0; i < m; ++i) { pr[i] = expf((lg[idx[i]] - lg[idx[0]]) / temp); s += pr[i]; }
  if (g_topp < 1) { float c = 0; int j = 0; while (j < m && c < g_topp * s) c += pr[j++]; if (!j) c = pr[j++]; m = j; s = c; }
  float r = (float)rand_r(seed) / (float)RAND_MAX * s; for (int i = 0; i < m; ++i) { r -= pr[i]; if (r <= 0) return idx[i]; }
  return idx[m - 1];
}

// per-thread uclamp.min (sched_setattr): the sched_pixel governor otherwise leaves the cores near 400 MHz during the
// millisecond CPU phases between NPU calls. env BN_UCLAMP = 0..1024 (default 1024; 0 = leave the governor alone)
struct bn_sched_attr { uint32_t size, sched_policy; uint64_t sched_flags; int32_t sched_nice; uint32_t sched_priority;
                       uint64_t sched_runtime, sched_deadline, sched_period; uint32_t sched_util_min, sched_util_max; };
static int set_uclamp(int umin) {
  struct bn_sched_attr a; memset(&a, 0, sizeof a); a.size = sizeof a;
  a.sched_flags = 0x08 | 0x10 | 0x20;                            // KEEP_POLICY | KEEP_PARAMS | UTIL_CLAMP_MIN
  a.sched_util_min = umin; return (int)syscall(SYS_sched_setattr, 0, &a, 0);
}
// ---- persistent chat: the model state (DeltaNet, KV, drafter ring) stays valid for tk[0..pos); a turn reads only its own new tokens
static volatile sig_atomic_t g_stop; static void on_int(int s) { (void)s; g_stop = 1; }
static void chat_reset(void) {                                   // back to position 0 (KV rows are overwritten, masks follow the position)
  q_drain(); g_redo_n = 0; pics_cut(0);
  for (int il = 0; il < NL; ++il) if (!is_attn(il)) for (int x = 0; x < 2; ++x) {
    memset(g_dnS[il][x].host, 0, g_dnS[il][x].n); OK(Buffer_FlushCache(g_dnS[il][x].buf), "flush S0"); memset(g_dnC[il][x].host, 0, g_dnC[il][x].n); OK(Buffer_FlushCache(g_dnC[il][x].buf), "flush C0");
    g_dncur[il] = g_dncom[il] = 0;
  }
}
static void (*g_tick)(int done, int total); static int g_pf_ok;    // g_tick: called before every chunk (server: has the client left? how far is it?); g_pf_ok: g_pfeat belongs to the last finished prompt
static int chat_prefill(const llama_token *tk, int from, int to, float *lg) {   // 0 = ok, -1 = no memory for the KV segment, -2 = stopped, -3 = a picture is missing
  if (g_natt > 0 && !natt_reserve(to + MAXB)) return -1;
  g_pbase = to - from > g_dwin ? to - g_dwin : from;             // the drafter only needs the last window
  for (int k = 0; k < g_npic; ++k) { const int e = g_pic[k].row + g_pic[k].n; if (g_pic[k].row < to && e > g_pbase && e <= to) g_pbase = e; }   // and only text: it starts again after the last picture
  if (!pics_ready(from, to)) return -3; g_pf_ok = 0;
  for (int i = from; i < to && !g_stop; i += MAXB) { if (g_tick) { g_tick(i - from, to - from); if (g_stop) break; } const int nb = to - i < MAXB ? to - i : MAXB; forward4(tk + i, i, nb, i + nb == to ? lg : NULL); pfeat_store(g_feat4, nb, i); }
  if (g_stop) return -2;
  if (g_ds) { if (from == 0) { dspark_reset(g_ds, g_pbase); if (g_ds_npu) dsn_reset(g_pbase); } ds_ctx(g_pfeat, to - g_pbase, g_pbase); }
  g_pf_ok = 1; return 0;
}
typedef void (*emit_fn)(const char *s, int n, void *u);
typedef struct { int ngen, nverify, nsingle, ndraft, nacc, why; } GenStat;   // why: 1 end token, 2 length, 3 stopped, 4 memory
// writes tokens from lg on; afterwards tk[0..*pos) is in the model state and tk[*pos..*nh) (0 or 1 token) is not yet
static GenStat chat_gen(const struct llama_vocab *vocab, llama_token *tk, int *pnh, int *ppos, float *lg, int npred, float temp, int topk, unsigned *seed, emit_fn emit, void *u) {
  GenStat r = { 0 }; if (g_ad < 0) ad_init(); int pos = *ppos, nh = *pnh; char piece[256]; int t = sample(lg, g_nv, temp, topk, seed);
  for (;;) {
    if (llama_vocab_is_eog(vocab, t)) { r.why = 1; break; }
    if (r.ngen >= npred) { r.why = 2; break; }
    int k = llama_token_to_piece(vocab, t, piece, sizeof piece, 0, false); if (k > 0) emit(piece, k, u);
    tk[nh++] = t; r.ngen++;
    if (pos + MAXB + 1 >= g_ctx) { r.why = 2; break; }
    if (g_stop) { r.why = 3; break; }
    if (g_natt > 0 && !natt_reserve(pos + MAXB + 1)) { r.why = 4; break; }
    int d[MAXB], nd = 0, maxd = g_spec; if (maxd > npred - r.ngen) maxd = npred - r.ngen;
    int src = 0; if (g_ad > 0) nd = ad_draft(t, pos, tk, nh, d, maxd, &src); else
    if (maxd > 0) { nd = draft_ngram(tk, nh, d, maxd); if (nd < maxd && g_ds) nd = ds_draft(t, pos, d, maxd); }
    if (!nd) { forward(t, pos, lg); if (g_ds) ds_ctx(g_feat1, 1, pos); pos++; r.nsingle++; if (g_ad > 0) ad_note(AD_ONE, 1); t = sample(lg, g_nv, temp, topk, seed); continue; }
    int ch[MAXB]; ch[0] = t; for (int i = 0; i < nd; ++i) ch[i + 1] = d[i];
    forward4m(ch, pos, nd + 1, NULL, 1); r.nverify++; r.ndraft += nd;
    int a = 0, x; for (;;) { x = sample(g_L4 + (size_t)a * g_nv, g_nv, temp, topk, seed); if (a < nd && x == d[a]) { ++a; continue; } break; }
    for (int i = 0; i < a; ++i) if (llama_vocab_is_eog(vocab, d[i])) { a = i; x = d[i]; break; }   // never commit past an end token
    if (g_ad > 0) ad_note(src == 1 ? AD_N : nd == 1 ? AD_TWO : AD_FOUR, a + 1);
    spec_commit(a + 1, nd + 1); if (g_ds) ds_ctx(g_feat4, a + 1, pos); pos += a + 1; r.nacc += a;
    for (int i = 0; i < a; ++i) { k = llama_token_to_piece(vocab, d[i], piece, sizeof piece, 0, false); if (k > 0) emit(piece, k, u); tk[nh++] = d[i]; r.ngen++; }
    t = x;
  }
  *ppos = pos; *pnh = nh; return r;
}
#include "bonsai_state_w.inc"
static void emit_stdout(const char *s, int n, void *u) { (void)u; fwrite(s, 1, n, stdout); fflush(stdout); }
// --repl: one line = one message ("\n" typed as backslash-n = line break); /reset /think /save NAME /load NAME /file PATH /quit, Ctrl-C stops the reply
static int repl(const struct llama_vocab *vocab, int npred, float temp, int topk, unsigned seed, int think) {
  llama_token *tk = malloc(sizeof(llama_token) * (g_ctx + 64)); float *lg = malloc(sizeof(float) * g_nv); int nh = 0, pos = 0; static char line[1 << 18];
  struct sigaction sa = { .sa_handler = on_int }; sigaction(SIGINT, &sa, NULL);
  const int tty = isatty(0); if (getenv("BN_FAKE_POS")) {         // speed test only: pretend that many positions are filled (zero K/V rows)
    pos = nh = atoi(getenv("BN_FAKE_POS")); memset(tk, 0, sizeof(llama_token) * nh); if (!natt_reserve(pos + 1)) { fprintf(stderr, "no memory for %d positions (MemAvailable %ld MB)\n", pos, mem_avail_mb()); return 1; }
    fprintf(stderr, "[test] starting at position %d, %d KV segments (%d MB), MemAvailable %ld MB\n", pos, g_nseg, g_nseg * seg_mb(), mem_avail_mb()); }
  fputs("READY\n", stdout);
  for (;;) {
    if (tty) { fputs("\n\033[1;32m> \033[0m", stdout); } fflush(stdout); g_stop = 0;
    npu_wake(0); char *got = fgets(line, sizeof line, stdin); npu_wake(1);
    if (!got) { if (g_stop && !feof(stdin)) { clearerr(stdin); continue; } break; }
    line[strcspn(line, "\n")] = 0; if (!*line) continue;
    if (!strcmp(line, "/quit") || !strcmp(line, "/exit")) break;
    if (!strcmp(line, "/reset")) { chat_reset(); nh = pos = 0; puts("[new conversation]"); continue; }
    if (!strcmp(line, "/think")) { think = !think; printf("[thinking %s]\n", think ? "on" : "off"); continue; }
    if (!strncmp(line, "/save ", 6) || !strncmp(line, "/load ", 6)) {
      const double t0 = now_ms(); const char *e = line[1] == 's' ? state_save(line + 6, tk, nh, pos, NULL, 0) : state_load(line + 6, tk, &nh, &pos, NULL, NULL);
      if (e) printf("[%s]\n", e); else printf("[%s: %d tokens, %.1f s]\n", line[1] == 's' ? "saved" : "loaded", pos, (now_ms() - t0) / 1e3); continue;
    }
    char *ftext = NULL; if (!strncmp(line, "/file ", 6)) {       // the next message is this file's text, then a question typed after it
      size_t fn; if (!file_exists(line + 6)) { puts("[no such file]"); continue; } ftext = read_all(line + 6, &fn); if (!ftext) { puts("[cannot read this file]"); continue; } ftext = realloc(ftext, fn + 1); ftext[fn] = 0;
    }
    char *w = line; for (char *r = line; *r; ++r) { if (r[0] == '\\' && r[1] == 'n') { *w++ = '\n'; ++r; } else *w++ = *r; } *w = 0;
    const char *msg = ftext ? ftext : line; const size_t cap = strlen(msg) + 256; char *text = malloc(cap);
    snprintf(text, cap, "%s<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n%s", nh ? "<|im_end|>\n" : "", msg, think ? "<think>\n" : "<think>\n\n</think>\n\n");
    const int n = llama_tokenize(vocab, text, strlen(text), tk + nh, g_ctx - nh, false, true); free(text); free(ftext);
    if (n < 0 || nh + n + MAXB >= g_ctx) { puts("[context full: /reset]"); continue; }
    nh += n; const int from = pos; double t0 = now_ms(); const int rc = chat_prefill(tk, from, nh, lg);
    if (rc) { puts(rc == -1 ? "[no memory for more context]" : "[stopped]"); chat_reset(); nh = pos = 0; puts("[new conversation]"); continue; }
    pos = nh; double t1 = now_ms(); GenStat g = chat_gen(vocab, tk, &nh, &pos, lg, npred, temp, topk, &seed, emit_stdout, NULL); double t2 = now_ms();
    fputs("\n", stdout); fflush(stdout);
    fprintf(stderr, "[turn] read %d new tokens in %.2f s (%.1f tok/s), wrote %d in %.2f s (%.2f tok/s), drafts %d of %d accepted, position %d%s\n", nh - g.ngen - from, (t1 - t0) / 1e3, 1e3 * (nh - g.ngen - from) / (t1 - t0),
            g.ngen, (t2 - t1) / 1e3, 1e3 * g.ngen / (t2 - t1), g.nacc, g.ndraft, pos, g.why == 4 ? ", stopped: memory floor" : g.why == 2 ? ", stopped: length" : "");
  }
  return 0;
}
#include "bonsai_serve.inc"
int main(int argc, char **argv) {
  if (argc < 3) { fprintf(stderr, "usage: %s <gguf> <model_dir> [-p prompt] [-n n] [-c ctx] [--ctk f32|f16|turbo3|turbo2] [--ctv ..] [-f prompt_file] [--chat] [--think] [--temp t] [--top-k k] [--seed s] [--dump-logits f] [--tokens \"ids\"] [--pb 4|1] [--no-pipe] [--spec N] [-t threads]\n", argv[0]); return 1; }
  const char *gp = argv[1], *md = argv[2], *prompt = "The capital of France is", *dump = NULL, *toks = NULL, *dsp = NULL;
  int npred = 32, chat = 0, do_repl = 0, port = 0, think = 0, topk = 40, threads = 4; float temp = 0; unsigned seed = 1;
  for (int a = 3; a < argc; ++a) {
    if (!strcmp(argv[a], "-p") && a + 1 < argc) prompt = argv[++a]; else if (!strcmp(argv[a], "-n") && a + 1 < argc) npred = atoi(argv[++a]);
    else if (!strcmp(argv[a], "-c") && a + 1 < argc) g_ctx = atoi(argv[++a]);
    else if ((!strcmp(argv[a], "--ctk") || !strcmp(argv[a], "--ctv")) && a + 1 < argc) {
      int t = kv_parse(argv[a + 1]); if (t < 0) { fprintf(stderr, "KV type must be f32, f16, turbo3 or turbo2\n"); return 1; }
      if (argv[a][4] == 'k') g_ctk = t; else g_ctv = t; ++a; }
    else if (!strcmp(argv[a], "-f") && a + 1 < argc) { size_t pn; char *pt = read_all(argv[++a], &pn); pt = realloc(pt, pn + 1); pt[pn] = 0; prompt = pt; } else if (!strcmp(argv[a], "--chat")) chat = 1; else if (!strcmp(argv[a], "--repl")) do_repl = 1; else if (!strcmp(argv[a], "--serve") && a + 1 < argc) port = atoi(argv[++a]);
    else if (!strcmp(argv[a], "--think")) think = 1; else if (!strcmp(argv[a], "--temp") && a + 1 < argc) temp = atof(argv[++a]);
    else if (!strcmp(argv[a], "--top-k") && a + 1 < argc) topk = atoi(argv[++a]); else if (!strcmp(argv[a], "--seed") && a + 1 < argc) seed = atoi(argv[++a]);
    else if (!strcmp(argv[a], "--dump-logits") && a + 1 < argc) dump = argv[++a]; else if (!strcmp(argv[a], "--tokens") && a + 1 < argc) toks = argv[++a];
    else if (!strcmp(argv[a], "--pb") && a + 1 < argc) g_pb = atoi(argv[++a]) > 1 ? 4 : 1; else if (!strcmp(argv[a], "--no-pipe")) g_pipe = 0;
    else if (!strcmp(argv[a], "--cool")) {                       // low-heat mode (2026-11-05, primes: 6.79 tok/s at 5.4 W vs 10.35 at 11.3 W;
      setenv("KMP_BLOCKTIME", "1", 0); setenv("BN_NPU_DN", "1", 0);   // 0.78 vs 1.08 J/token): OpenMP threads sleep after 1 ms instead of
    }                                                            // spinning 200 ms, DeltaNet on the NPU (env set before any parallel region)
    else if (!strcmp(argv[a], "--dspark") && a + 1 < argc) dsp = argv[++a]; else if (!strcmp(argv[a], "--no-dspark")) dsp = "";
    else if (!strcmp(argv[a], "--dspark-window") && a + 1 < argc) g_dwin = atoi(argv[++a]);
    else if (!strcmp(argv[a], "--npu-attn") && a + 1 < argc) g_natt = atoi(argv[++a]);
    else if (!strcmp(argv[a], "--npu-attn-min") && a + 1 < argc) g_natt_min = atoi(argv[++a]);
    else if (!strcmp(argv[a], "--spec") && a + 1 < argc) { g_spec = atoi(argv[++a]); if (g_spec < 0) g_spec = 0; if (g_spec > MAXB - 1) g_spec = MAXB - 1; }
    else if (!strcmp(argv[a], "-t") && a + 1 < argc) threads = atoi(argv[++a]); else if (!strcmp(argv[a], "--layers") && a + 1 < argc) g_nl = atoi(argv[++a]); else { fprintf(stderr, "unknown arg %s\n", argv[a]); return 1; }
  }
  {                                                              // root: leave the (possibly little-core) app cpuset; pin to big cores
    FILE *cs = fopen("/dev/cpuset/top-app/cgroup.procs", "w"); if (cs) { fprintf(cs, "%d\n", getpid()); fclose(cs); }
    const char *e = getenv("BN_CPUS"); unsigned long m = e ? strtoul(e, NULL, 16) : 0x7c; cpu_set_t set; CPU_ZERO(&set);
    for (int c = 0; c < 64; ++c) if (m >> c & 1) CPU_SET(c, &set);
    if (sched_setaffinity(0, sizeof set, &set)) perror("sched_setaffinity");
  }
  // quiet CPU by default (2026-11-06): OpenMP threads sleep at once (no 200 ms spin), idle cores stay in WFI (PM QoS 100 us) so NPU
  // completions wake the host fast, uclamp.min 1024 on the (mostly sleeping) threads in decode too. Old spin-wait defaults heated the
  // SoC: 2.5-3.1 cores busy at 3-4 GHz, TPU 90 C after ~60 s -> NPU throttled to ~590 MHz. BN_SPIN=1 restores them.
  if (!(getenv("BN_SPIN") && atoi(getenv("BN_SPIN")))) { setenv("KMP_BLOCKTIME", "0", 0); setenv("BN_DMA_LAT", "100", 0); setenv("BN_UCLAMP_DECODE", "1024", 0); }
  omp_set_num_threads(threads); g_dbg = getenv("BN_DUMP"); wht_init();
  if (getenv("BN_DUMPY")) {
    const char *e = getenv("BN_DUMPY"), *f = strchr(e, ':');
    for (const char *p = e; f && p < f; ) { int L = atoi(p); if (L >= 0 && L < NL) { char fn[1024]; snprintf(fn, sizeof fn, "%s_L%02d.f32", f + 1, L); if (is_attn(L)) g_dumpa[L] = fopen(fn, "wb"); else g_dumpy[L] = fopen(fn, "wb"); }
                                            p = strchr(p, ','); if (!p || p > f) break; ++p; }
  }
  // uclamp.min: prefill (CPU work hidden behind the NPU) default 1024, decode default 0. Measured 2026-11-04 (decode, 48 tok):
  // spin + uclamp 1024 = 5.00 tok/s at 8.9 W battery; spin without = 4.52 tok/s at 6.4 W (21% less energy per token).
  if (getenv("BN_DMA_LAT")) {                                    // PM QoS: keep idle cores out of the 420 us power-down state (WFI only)
    static int qfd = -1; int32_t us = atoi(getenv("BN_DMA_LAT")); qfd = open("/dev/cpu_dma_latency", O_WRONLY);   // held open = active
    if (qfd < 0 || write(qfd, &us, sizeof us) != sizeof us) perror("[bonsai_npu] /dev/cpu_dma_latency");
    else fprintf(stderr, "[bonsai_npu] cpu_dma_latency %d us held (cores idle in WFI)\n", us);
  }
  const int uc_pf = getenv("BN_UCLAMP") ? atoi(getenv("BN_UCLAMP")) : 1024, uc_dec = getenv("BN_UCLAMP_DECODE") ? atoi(getenv("BN_UCLAMP_DECODE")) : 0;
  { int bad = 0;
    #pragma omp parallel reduction(+:bad)
    bad += set_uclamp(uc_pf) != 0;
    if (bad && uc_pf) fprintf(stderr, "[bonsai_npu] uclamp.min %d failed on %d threads (need root)\n", uc_pf, bad); }
  if (getenv("BN_ATTN_BENCH")) return attn_bench(atoi(getenv("BN_ATTN_BENCH")));
  if (getenv("BN_SELFTEST")) return selftest();
  if (getenv("BN_BENCH4")) return bench4(atoi(getenv("BN_BENCH4")));
  double t0 = now_ms();
  // tokenizer (llama.cpp, vocab only)
  llama_log_set(quiet_log, NULL);
  struct llama_model_params mp = llama_model_default_params(); mp.vocab_only = true;
  struct llama_model *vm = llama_model_load_from_file(gp, mp); if (!vm) { fprintf(stderr, "vocab load failed\n"); return 1; }
  const struct llama_vocab *vocab = llama_model_get_vocab(vm); g_nv = llama_vocab_n_tokens(vocab);
  // GGUF mmap for CPU tensors
  struct gguf_init_params gip = { .no_alloc = true, .ctx = NULL }; g_gg = gguf_init_from_file(gp, gip);
  if (!g_gg) { fprintf(stderr, "gguf open failed\n"); return 1; }
  int fd = open(gp, O_RDONLY); struct stat st; fstat(fd, &st);
  g_map = mmap(NULL, st.st_size, PROT_READ, MAP_SHARED, fd, 0); g_data_off = gguf_get_data_offset(g_gg);
  char nm[128]; size_t cpu_bytes = 0;
  int natt_will = g_natt > 0;                                     // NPU attention (int4 segments) -> no CPU K/V arrays
  if (g_natt < 0) { char d1[1024], d2[1024]; snprintf(d1, sizeof d1, "%s/attn/AC1_B16384/p1.bin", md); snprintf(d2, sizeof d2, "%s/attn/T1_B1024/p1.bin", md); natt_will = file_exists(d1) || file_exists(d2); }
  for (int il = 0; il < NL; ++il) {
    if (is_attn(il)) {
      Att *a = &g_att[il];
      snprintf(nm, sizeof nm, "blk.%d.attn_q_norm.weight", il); a->qn = gt(nm, 0); snprintf(nm, sizeof nm, "blk.%d.attn_k_norm.weight", il); a->kn = gt(nm, 0);
      size_t nk = (size_t)KVH * g_ctx * kv_row(g_ctk), nv = (size_t)KVH * g_ctx * kv_row(g_ctv);
      if (natt_will) nk = nv = 1;
      a->K = calloc(nk, 1); a->V = calloc(nv, 1); cpu_bytes += natt_will ? 0 : nk + nv;
      if (!a->K || !a->V) { fprintf(stderr, "KV alloc failed (ctx %d, %s/%s): lower -c or use --ctk/--ctv turbo3\n", g_ctx, kv_name(g_ctk), kv_name(g_ctv)); return 1; }
    } else {
      Lin *l = &g_lin[il];
      snprintf(nm, sizeof nm, "blk.%d.ssm_conv1d.weight", il); l->conv = gt(nm, 0); snprintf(nm, sizeof nm, "blk.%d.ssm_a", il); l->a = gt(nm, 0);
      snprintf(nm, sizeof nm, "blk.%d.ssm_dt.bias", il); l->dt = gt(nm, 0); snprintf(nm, sizeof nm, "blk.%d.ssm_norm.weight", il); l->norm = gt(nm, 0);
      snprintf(nm, sizeof nm, "blk.%d.attn_norm.weight", il); l->anorm = gt(nm, 0); snprintf(nm, sizeof nm, "blk.%d.ssm_alpha.weight", il); l->wa = gt(nm, 41);
      snprintf(nm, sizeof nm, "blk.%d.ssm_beta.weight", il); l->wb = gt(nm, 41);
      l->cst = calloc(NCONV * 3, 4); l->S = calloc((size_t)VH * HD * HD, 4); cpu_bytes += (NCONV * 3 + (size_t)VH * HD * HD) * 4;
    }
  }
  // NPU programs
  npu_init(); size_t p1tot = 0, n1;
  if (g_nl < NL) g_pb = 1;
  for (int il = 0; il < NL && g_pb > 1; ++il) {                 // T=4 programs present for every layer?
    char d[1024]; snprintf(d, sizeof d, "%s/L%02d_mlp/t4_p0.bin", md, il); if (!file_exists(d)) { fprintf(stderr, "[bonsai_npu] no %s: token-by-token prefill\n", d); g_pb = 1; }
  }
  { char d[1024]; snprintf(d, sizeof d, "%s/M62/t4_p0.bin", md); g_merged = g_nl == NL && file_exists(d) && !(getenv("BN_MERGED") && !atoi(getenv("BN_MERGED"))); }
  if (g_merged) {                                                // L00_in + M00..M62 + L63_mlp (+ T=4 variants on the same p1)
    char d[1024], b[1024], p0[1024]; void *p1;
    { char fd[1024]; snprintf(fd, sizeof fd, "%s/F62/t4_p0.bin", md); int allf = file_exists(fd);
      for (int il = 0; il < NL - 1 && allf; ++il) if (!is_attn(il)) { snprintf(fd, sizeof fd, "%s/F%02d/p1.bin", md, il); allf &= file_exists(fd); }
      g_fused = allf && g_pb > 1 && !(getenv("BN_FUSED") && !atoi(getenv("BN_FUSED")));
      if (g_fused) setenv("BN_NPU_DN", "1", 1);
      g_hyb = g_fused && !(getenv("BN_HYBRID") && !atoi(getenv("BN_HYBRID")));
      for (int il = 0; il < NL - 1 && g_hyb; ++il) if (!is_attn(il)) { snprintf(fd, sizeof fd, "%s/F%02d/t4h_p0.bin", md, il); g_hyb &= file_exists(fd); }
      snprintf(fd, sizeof fd, "%s/dn/t4b/p1.bin", md); g_sb = g_hyb && file_exists(fd) && !(getenv("BN_SB") && !atoi(getenv("BN_SB")));
      for (int il = 0; il < NL - 1 && g_sb; ++il) if (!is_attn(il)) { snprintf(fd, sizeof fd, "%s/F%02d/sb_p0.bin", md, il); g_sb &= file_exists(fd); } }                // (state + constants buffers and the redo program come from the DeltaNet block)
    snprintf(d, sizeof d, "%s/L00_in", md); g_in[0] = prog_load(d, &n1, &p1); p1tot += n1;
    if (g_pb > 1) { snprintf(b, sizeof b, "%s/t4_lin_in", md); snprintf(p0, sizeof p0, "%s/t4_p0.bin", d); g_in4[0] = prog_load_shared(b, p0, p1); }
    for (int il = 0; il < NL - 1; ++il) {
      if (g_fused && !is_attn(il)) {
        snprintf(d, sizeof d, "%s/F%02d", md, il);
        if (g_sb) {                                              // bf16-state program: desc/p2 from fu_*_sb, p0 = F<nn>/sb_p0.bin, same p1
          char ds[1024], p0s[1024], p1s[1024], p2s[1024]; const char *ty = is_attn(il + 1) ? "fu_att_sb" : "fu_lin_sb";
          snprintf(ds, sizeof ds, "%s/%s/desc.bin", md, ty); snprintf(p2s, sizeof p2s, "%s/%s/p2.bin", md, ty);
          snprintf(p0s, sizeof p0s, "%s/sb_p0.bin", d); snprintf(p1s, sizeof p1s, "%s/p1.bin", d);
          g_fu[il] = prog_reg(d, ds, p0s, p1s, p2s, NULL, &p1, &n1);
        } else g_fu[il] = prog_load(d, &n1, &p1);
        p1tot += n1;
        if (g_hyb) { snprintf(b, sizeof b, "%s/%s", md, is_attn(il + 1) ? "t4_mg_att" : "t4_mg_lin"); snprintf(p0, sizeof p0, "%s/t4h_p0.bin", d); g_mg4[il] = prog_load_shared(b, p0, p1); }
        else { snprintf(b, sizeof b, "%s/%s", md, is_attn(il + 1) ? "t4_fu_att" : "t4_fu_lin"); snprintf(p0, sizeof p0, "%s/t4_p0.bin", d); g_fu4[il] = prog_load_shared(b, p0, p1); }
        continue;
      }
      snprintf(d, sizeof d, "%s/M%02d", md, il); g_mg[il] = prog_load(d, &n1, &p1); p1tot += n1;
      if (g_pb > 1) { snprintf(b, sizeof b, "%s/%s", md, is_attn(il + 1) ? "t4_mg_att" : "t4_mg_lin"); snprintf(p0, sizeof p0, "%s/t4_p0.bin", d); g_mg4[il] = prog_load_shared(b, p0, p1); }
    }
    snprintf(d, sizeof d, "%s/L%02d_mlp", md, NL - 1); g_mlp[NL - 1] = prog_load(d, &n1, &p1); p1tot += n1;
    if (g_pb > 1) { snprintf(b, sizeof b, "%s/t4_mlp", md); snprintf(p0, sizeof p0, "%s/t4_p0.bin", d); g_mlp4[NL - 1] = prog_load_shared(b, p0, p1); }
    g_pad4 = buf_new((size_t)MAXB * D * 4, NULL); if (g_fused) g_pad4b = buf_new((size_t)MAXB * D * 4, NULL);
  }
  for (int il = 0; il < g_nl && !g_merged; ++il) {
    char d[1024], b[1024], p0[1024]; void *p1in, *p1mlp;
    snprintf(d, sizeof d, "%s/L%02d_in", md, il); g_in[il] = prog_load(d, &n1, &p1in); p1tot += n1;
    if (g_pb > 1) { snprintf(b, sizeof b, "%s/%s", md, is_attn(il) ? "t4_att_in" : "t4_lin_in"); snprintf(p0, sizeof p0, "%s/t4_p0.bin", d); g_in4[il] = prog_load_shared(b, p0, p1in); }
    snprintf(d, sizeof d, "%s/L%02d_mlp", md, il); g_mlp[il] = prog_load(d, &n1, &p1mlp); p1tot += n1;
    if (g_pb > 1) { snprintf(b, sizeof b, "%s/t4_mlp", md); snprintf(p0, sizeof p0, "%s/t4_p0.bin", d); g_mlp4[il] = prog_load_shared(b, p0, p1mlp); }
  }
  for (int j = 0; j < NHEAD_PROG && g_nl == NL; ++j) {
    char d[1024]; snprintf(d, sizeof d, "%s/head%d", md, j); g_head[j] = prog_load(d, &n1, &g_head_p1[j]); p1tot += n1;
    void *ti; OK(Graph_GetOutputTensor(g_head[j], 0, &ti), "head out"); g_head_n[j] = TensorInfo_SizeBytes(ti) / 4;
    if (g_pb > 1) {                                              // T=4 head on the same p1 (verify: logits for 4 rows per pass)
      char b4d[1024], b4p0[1024], b4p2[1024]; snprintf(b4d, sizeof b4d, "%s/t4_desc.bin", d); snprintf(b4p0, sizeof b4p0, "%s/t4_p0.bin", d); snprintf(b4p2, sizeof b4p2, "%s/t4_p2.bin", d);
      if (file_exists(b4p0)) g_head4[j] = prog_reg(b4p0, b4d, b4p0, NULL, b4p2, g_head_p1[j], NULL, NULL); else g_spec = 0;
    }
  }
  int vt = 0; for (int j = 0; j < NHEAD_PROG; ++j) vt += g_head_n[j];
  if (g_nl == NL && vt != g_nv) { fprintf(stderr, "head programs cover %d rows, vocab %d\n", vt, g_nv); return 1; }
  g_h[0] = buf_new(D * 4, NULL); g_h[1] = buf_new(D * 4, NULL); g_ylinv[0] = buf_new(NY_LIN * 4, NULL); g_ylinv[1] = buf_new(NY_LIN * 4, NULL); g_yatt = buf_new(NY_ATT * 4, NULL);
  g_o = buf_new(NO * 4, NULL); for (int j = 0; j < NHEAD_PROG && g_nl == NL; ++j) g_lg[j] = buf_new(g_head_n[j] * 4, NULL);
  if (g_pb > 1) { g_H4[0] = buf_new(MAXB * D * 4, NULL); g_H4[1] = buf_new(MAXB * D * 4, NULL); g_Y4linv[0] = buf_new(MAXB * NY_LIN * 4, NULL); g_Y4linv[1] = buf_new(MAXB * NY_LIN * 4, NULL);
                  g_Y4att = buf_new(MAXB * NY_ATT * 4, NULL); g_O4 = buf_new(MAXB * NO * 4, NULL);
                  for (int x = 0; x < 2; ++x) { Lane *l = &g_ln[x]; l->H[0] = buf_new(MAXB * D * 4, NULL); l->H[1] = buf_new(MAXB * D * 4, NULL);
                    l->Ylin = buf_new(MAXB * NY_LIN * 4, NULL); l->Yatt = buf_new(MAXB * NY_ATT * 4, NULL); l->O = buf_new(MAXB * NO * 4, NULL); }
                  pthread_t th; pthread_create(&th, NULL, npu_worker, NULL); pthread_detach(th);
                  for (int j = 0; j < NHEAD_PROG && g_head4[j]; ++j) g_lg4[j] = buf_new((size_t)MAXB * g_head_n[j] * 4, NULL);
                  g_L4 = malloc(sizeof(float) * MAXB * g_nv); }
  if (g_pb < 2 || g_nl < NL) g_spec = 0;
  { char d[1024]; snprintf(d, sizeof d, "%s/attn/AC1_B16384/p1.bin", md);            // NPU int4-KV attention: default on when installed
    if (!file_exists(d)) snprintf(d, sizeof d, "%s/attn/T1_B1024/p1.bin", md);
    if (g_natt < 0) g_natt = file_exists(d);
    if (g_natt > 0 && !file_exists(d)) { fprintf(stderr, "[bonsai_npu] --npu-attn 1 but %s missing\n", d); return 1; }
    if (g_natt > 0) {
      double t0n = now_ms(); const int cmax = natt_init(md);
      if (g_ctx > cmax) { fprintf(stderr, "[bonsai_npu] NPU attention: context capped at %d (%s)\n", cmax, cmax == SEG ? "chunk programs attn/AC* missing" : "model max"); g_ctx = cmax; }
      if (!natt_reserve(1)) { fprintf(stderr, "[bonsai_npu] NPU attention: no memory for the first KV segment\n"); return 1; }
      if (getenv("BN_NATT_TEST")) return natt_test(getenv("BN_NATT_TEST"));
      fprintf(stderr, "[bonsai_npu] NPU attention: int4 Hadamard KV in %d-position segments of %d MB, allocated as the context grows (floor MemAvailable %d MB); context up to %d; init %.1f s%s\n",
              SEG, seg_mb(), g_kvfloor, g_ctx, (now_ms() - t0n) / 1e3, g_w ? "; cache = live program weights (attn_w)" : "");
      // the pair pipeline then issues attention NPU calls from the main thread while the worker runs layer programs: verified
      // bit-identical to the non-pipelined path (2026-11-04)
    } }
  { char t1p[1024], t4p[1024]; snprintf(t1p, sizeof t1p, "%s/dn/t1/p1.bin", md); snprintf(t4p, sizeof t4p, "%s/dn/%s/p1.bin", md, g_sb ? "t4b" : "t4");
    // DeltaNet recurrence on the NPU ($M/dn/t{1,4}: scripts/dn_step.py bf16, state + conv state as I/O, constants as inputs = one program
    // for all 48 layers). Measured 2026-11-04: mean KL 0.0052 vs the exact CPU recurrence over 839 tokens. BN_NPU_DN=0 -> exact CPU.
    // OPT-IN (BN_NPU_DN=1): as separate per-layer programs with f32 state I/O (~6 MB per call) it is slower AND draws more power than
    // the CPU recurrence (2026-11-05: primes 7.93 vs 10.04 tok/s, 8.8 vs 8.2 W). Pays off only fused into the merged programs.
    if (g_nl == NL && file_exists(t1p) && file_exists(t4p) && getenv("BN_NPU_DN") && atoi(getenv("BN_NPU_DN"))) {
      char d[1024], p0[1024];
      snprintf(d, sizeof d, "%s/dn/t1/desc.bin", md); snprintf(p0, sizeof p0, "%s/dn/t1/p0.bin", md); if (!g_sb) g_dnprog = prog_reg("npu deltanet T1", d, p0, t1p, "/nonexistent", NULL, NULL, NULL);   // (f32 state; with g_sb T=1 is the fused program)
      snprintf(d, sizeof d, "%s/dn/%s/desc.bin", md, g_sb ? "t4b" : "t4"); snprintf(p0, sizeof p0, "%s/dn/%s/p0.bin", md, g_sb ? "t4b" : "t4"); g_dnprog4 = prog_reg("npu deltanet T4", d, p0, t4p, "/nonexistent", NULL, NULL, NULL);
      { char p1c[1024]; snprintf(p1c, sizeof p1c, "%s/dn/t4c/p1.bin", md);
        if (g_sb && g_hyb && file_exists(p1c) && !(getenv("BN_AB") && !atoi(getenv("BN_AB")))) {   // BN_AB=0 -> alpha/beta on the CPU
          snprintf(d, sizeof d, "%s/dn/t4c/desc.bin", md); snprintf(p0, sizeof p0, "%s/dn/t4c/p0.bin", md);
          g_dnprog4ab = prog_reg("npu deltanet T4 + alpha/beta", d, p0, p1c, "/nonexistent", NULL, NULL, NULL); g_abchk = getenv("BN_AB_CHECK") != NULL;
          for (int nb = 1; nb <= MAXB; ++nb) { float m[MAXB * 2]; for (int t = 0; t < MAXB; ++t) { m[2 * t] = t < nb ? 1.0f : 0.0f; m[2 * t + 1] = t < nb ? 0.0f : -30000.0f; } g_abm[nb] = buf_new(sizeof m, m); }
          g_abo = buf_new((size_t)MAXB * 2 * VH * 4, NULL);
        } }
      for (int il = 0; il < NL; ++il) if (!is_attn(il)) {
        Lin *l = &g_lin[il]; float *cw = malloc(4 * NCONV * 4);
        for (int c = 0; c < NCONV; ++c) for (int j = 0; j < 4; ++j) cw[(size_t)j * NCONV + c] = l->conv[c * 4 + j];
        g_dnP[il][0] = buf_new(4 * NCONV * 4, cw); g_dnP[il][1] = buf_new(VH * 4, l->a); g_dnP[il][2] = buf_new(VH * 4, l->dt); g_dnP[il][3] = buf_new(HD * 4, l->norm); free(cw);
        for (int x = 0; x < 2; ++x) { g_dnS[il][x] = buf_new((size_t)VH * HD * HD * (g_sb ? 2 : 4), NULL); g_dnC[il][x] = buf_new(3 * NCONV * 4, NULL); }
        if (g_dnprog4ab) {                                       // attn_norm + [alpha | beta] weights as fp16 [5120][96] (+-d: exact)
          _Float16 *w = malloc((size_t)D * 2 * VH * 2);
          for (int r = 0; r < 2 * VH; ++r) { const uint8_t *row = (r < VH ? l->wa : l->wb) + (size_t)(r % VH) * (D / 128) * 18;
            for (int gq = 0; gq < D / 128; ++gq) { const uint8_t *bk = row + gq * 18; const _Float16 dv = (_Float16)h2f((uint16_t)(bk[0] | bk[1] << 8));
              for (int i = 0; i < 128; ++i) w[(size_t)(gq * 128 + i) * 2 * VH + r] = ((bk[2 + i / 8] >> (i % 8)) & 1) ? dv : -dv; } }
          g_dnAB[il][0] = buf_new(D * 4, l->anorm); g_dnAB[il][1] = buf_new((size_t)D * 2 * VH * 2, w); free(w);
        }
      }
      g_dny1 = buf_new(NY_LIN * 4, NULL); g_dno1 = buf_new(NO * 4, NULL); g_dnYr = buf_new((size_t)MAXB * NY_LIN * 4, NULL); g_dnOr = buf_new((size_t)MAXB * NO * 4, NULL);
      g_pipe = 0;                                                // (the two-lane prefill pipeline only hid CPU DeltaNet time)
      fprintf(stderr, "[bonsai_npu] DeltaNet recurrence on the NPU (bf16 math, %s state; %s/dn)%s\n", g_sb ? "bf16" : "f32", md, g_dnprog4ab ? "; T=4 alpha/beta in the DeltaNet program (dn/t4c)" : "");
    }
  }
  for (int il = 0; il < NL; ++il) g_tapi[il] = -1;
  if (g_spec && (!dsp || *dsp)) {                                // DSpark drafter: --dspark path, default <gguf dir>/Bonsai-27B-dspark-Q4_1.gguf
    static char dp[1024]; if (!dsp) { const char *sl = strrchr(gp, '/'); snprintf(dp, sizeof dp, "%.*sBonsai-27B-dspark-Q4_1.gguf", sl ? (int)(sl - gp + 1) : 0, gp); dsp = dp; }
    if (file_exists(dsp)) {
      double td = now_ms(); g_ds = dspark_load(dsp, g_dwin);
      if (g_ds) {
        const int *tl = dspark_target_layers(g_ds); for (int c = 0; c < NCAP; ++c) if (tl[c] >= 0 && tl[c] < NL - 1) g_tapi[tl[c]] = c;
        g_feat4 = malloc(sizeof(float) * MAXB * NCAP * D); g_feat1 = malloc(sizeof(float) * NCAP * D);
        for (int x = 0; x < 2; ++x) g_lnfeat[x] = malloc(sizeof(float) * MAXB * NCAP * D);
        g_pfeat = malloc(sizeof(float) * (size_t)g_dwin * NCAP * D); g_dh = buf_new((size_t)MAXB * D * 4, NULL); g_wt_onorm = gt("output_norm.weight", 0);
        char dt_[1024], dc_[1024]; snprintf(dt_, sizeof dt_, "%s/dspark/trunk%d/p1.bin", md, DSP - 1); snprintf(dc_, sizeof dc_, "%s/dspark/ctx/p1.bin", md);
        if (file_exists(dt_) && file_exists(dc_) && g_dwin == DSW && !(getenv("BN_DS_NPU") && !atoi(getenv("BN_DS_NPU")))) dsn_init(md);
        fprintf(stderr, "[bonsai_npu] DSpark drafter %s (taps %d %d %d %d %d, window %d) loaded in %.1f s; trunk + context on the %s\n", dsp, tl[0], tl[1], tl[2], tl[3], tl[4], g_dwin,
                (now_ms() - td) / 1e3, g_ds_npu ? (g_mk_prog ? "NPU (context + 3 trunk programs + Markov step)" : "NPU (context + 3 trunk programs; Markov on CPU)") : "CPU");
      }
    }
  }
  if (g_spec) for (int il = 0; il < NL; ++il) if (!is_attn(il)) {
    Lin *l = &g_lin[il]; l->cstn = calloc(NCONV * 3, 4); l->Sn = calloc((size_t)VH * HD * HD, 4);
    g_ysave[il] = malloc((size_t)MAXB * NY_LIN * 4); g_absave[il] = malloc((size_t)MAXB * 2 * VH * 4); cpu_bytes += ((size_t)VH * HD * HD + NCONV * 3) * 4;
  }
  fprintf(stderr, "[bonsai_npu] loaded in %.1f s: %d NPU programs%s%s, weights %.0f MB, dma-buf %.0f MB, CPU state %.0f MB at full ctx %d (KV %s), %d threads\n",
          (now_ms() - t0) / 1e3, g_merged ? NL + 1 + NHEAD_PROG : 2 * NL + NHEAD_PROG, g_hyb ? " (fused DeltaNet+mlp+inproj T=1; T=4 = chunked DeltaNet + merged mlp+inproj on the fused weights)" : g_fused ? " (fused DeltaNet+mlp+inproj / merged mlp+inproj)" : g_merged ? " (merged mlp+inproj)" : "", g_pb > 1 ? (g_merged ? " + 65 T=4 programs (shared weights)" : " + 128 T=4 prefill programs (shared weights)") : "", p1tot / 1e6, g_dma / 1e6, cpu_bytes / 1e6, g_ctx, g_natt > 0 ? "int4 NPU segments, dma-buf allocated as used" : g_ctk == g_ctv ? kv_name(g_ctk) : "CPU turbo, pages touched as used", threads);
  { char d[1024], p0[1024], p1[1024]; snprintf(p1, sizeof p1, "%s/dn/cm4/p1.bin", md); const char *e = getenv("BN_COMMIT");
    if (g_dnprog4ab && g_spec && file_exists(p1) && !(e && !atoi(e))) {   // default (BN_COMMIT=0 = rerun by dn/t4b): faster on hard text; ten prompts vs exact CPU math: 9 of 10 identical, the rerun 7 of 10
      snprintf(d, sizeof d, "%s/dn/cm4/desc.bin", md); snprintf(p0, sizeof p0, "%s/dn/cm4/p0.bin", md); g_commit = prog_reg("npu deltanet commit", d, p0, p1, "/nonexistent", NULL, NULL, NULL);
      snprintf(d, sizeof d, "%s/dn/t4d/desc.bin", md); snprintf(p0, sizeof p0, "%s/dn/t4d/p0.bin", md); snprintf(p1, sizeof p1, "%s/dn/t4d/p1.bin", md); g_dnprog4cm = prog_reg("npu deltanet T4 + factors", d, p0, p1, "/nonexistent", NULL, NULL, NULL);
      for (int il = 0; il < NL; ++il) if (!is_attn(il)) { g_cmK[il] = buf_new((size_t)MAXB * VH * HD * 4, NULL); g_cmD[il] = buf_new((size_t)MAXB * VH * HD * 4, NULL); g_cmC[il] = buf_new((size_t)MAXB * VH * 4, NULL); }
      for (int n = 1; n < MAXB; ++n) { float a[MAXB], b[MAXB]; for (int t = 0; t < MAXB; ++t) { a[t] = t < n; b[t] = t >= n; } g_cmOn[n] = buf_new(sizeof a, a); g_cmOff[n] = buf_new(sizeof b, b); }
    } }
  g_q = g_dnprog4ab && !g_pipe && !g_abchk && !g_dbg && !(getenv("BN_Q") && !atoi(getenv("BN_Q")));
  if (g_q) {
    for (int k = 0; k < 2; ++k) g_H4e[k] = buf_new((size_t)MAXB * D * 4, NULL);
    for (int c = 0; c < NCAP && g_ds; ++c) { g_H4tap[c] = buf_new((size_t)MAXB * D * 4, NULL); g_h1tap[c] = buf_new(D * 4, NULL); }
    for (int il = 0; il < NL && g_spec; ++il) { g_Hv[il + 1] = buf_new((size_t)MAXB * D * 4, NULL); if (!is_attn(il)) { g_Yv[il] = buf_new((size_t)MAXB * NY_LIN * 4, NULL); g_Yr[il] = buf_new((size_t)MAXB * NY_LIN * 4, NULL); g_abv[il] = buf_new((size_t)MAXB * 2 * VH * 4, NULL); } }
    fprintf(stderr, "[bonsai_npu] queued NPU submits on (BN_Q=0 -> wait after every program)%s\n", g_commit ? "; partial commits by dn/cm4" : "");
  }
  if (do_repl || port) {
    if (!g_q || !g_natt) { fprintf(stderr, "--repl / --serve need the queued NPU path (fused programs + NPU attention)\n"); return 1; }
    if (port) vis_init(gp);
    return port ? serve(vocab, port, temp, topk) : repl(vocab, npred, temp, topk, seed, think);
  }
  // prompt
  llama_token *tk = malloc(sizeof(llama_token) * (g_ctx + 8)); int nt = 0;
  if (toks) { for (char *s = (char *)toks, *e; *s; s = e) { long v = strtol(s, &e, 10); if (e == s) break; tk[nt++] = (llama_token)v; } }
  else {
    char *text = malloc(strlen(prompt) + 256);
    if (chat) sprintf(text, "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n%s", prompt, think ? "<think>\n" : "<think>\n\n</think>\n\n");
    else strcpy(text, prompt);
    nt = llama_tokenize(vocab, text, strlen(text), tk, g_ctx, false, true); free(text);
    if (nt < 0) { fprintf(stderr, "prompt too long\n"); return 1; }
  }
  FILE *df = dump ? fopen(dump, "wb") : NULL;
  float *lg = malloc(sizeof(float) * g_nv); char piece[256];
  if (g_natt > 0 && !natt_reserve(nt + MAXB)) { fprintf(stderr, "[bonsai_npu] prompt of %d tokens needs %d KV segments of %d MB: MemAvailable %ld MB, floor %d MB\n", nt, (nt + MAXB + SEG - 1) / SEG, seg_mb(), mem_avail_mb(), g_kvfloor); return 1; }
  double tp = now_ms(); const double cp0 = proc_cpu_ms(); g_npu_ms = 0; g_wait_ms = 0; g_cpu_ms = 0; g_att_ms = 0; g_ab_ms = 0; g_calls = 0; g_npuatt_ms = 0;
  if (g_pb > 1) {                                                // batched prefill: 4 tokens per pass; only the last chunk runs the head
    int i = 0;
    g_pbase = nt > g_dwin ? nt - g_dwin : 0;
    if (df && getenv("BN_DUMP4") && g_head4[0]) {
      const int stride = getenv("BN_DUMP_STRIDE") ? atoi(getenv("BN_DUMP_STRIDE")) : 1;   // dump the chunks i/4 % stride == 0
      for (; i < nt; i += MAXB) { int nb = nt - i < MAXB ? nt - i : MAXB; forward4m(tk + i, i, nb, NULL, 2); if ((i / MAXB) % stride == 0) fwrite(g_L4, 4, (size_t)nb * g_nv, df); pfeat_store(g_feat4, nb, i); }
      memcpy(lg, g_L4 + (size_t)((nt - 1) % MAXB) * g_nv, sizeof(float) * g_nv); fclose(df); df = NULL;
    }
    if (g_pipe) for (; nt - i > MAXB; i += 2 * MAXB) {
      int nbB = nt - i - MAXB < MAXB ? nt - i - MAXB : MAXB; forward_pair(tk + i, i, nbB, i + MAXB + nbB == nt ? lg : NULL);
      pfeat_store(g_lnfeat[0], MAXB, i); pfeat_store(g_lnfeat[1], nbB, i + MAXB);
    }
    for (; i < nt; i += MAXB) { int nb = nt - i < MAXB ? nt - i : MAXB; forward4(tk + i, i, nb, i + nb == nt ? lg : NULL); pfeat_store(g_feat4, nb, i); }
    if (df) fwrite(lg, 4, g_nv, df);                             // (dump: last prompt position only; BN_DUMP4=1 -> every position via the T=4 heads)
  } else { int every = getenv("BN_DUMP_EVERY") ? atoi(getenv("BN_DUMP_EVERY")) : 1;
    for (int i = 0; i < nt; ++i) { forward(tk[i], i, lg); if (df && i % every == every - 1) fwrite(lg, 4, g_nl < NL ? D : g_nv, df); } }
  if (g_ds && nt > 0) { dspark_reset(g_ds, g_pbase); if (g_ds_npu) dsn_reset(g_pbase); ds_ctx(g_pfeat, nt - g_pbase, g_pbase); }
  if (g_nl < NL) { fprintf(stderr, "[bonsai_npu] %d layers x %d tokens: NPU %.0f ms, CPU %.0f ms\n", g_nl, nt, g_npu_ms, g_cpu_ms); if (df) fclose(df); return 0; }
  double prefill = now_ms() - tp, pf_npu = g_npu_ms, pf_cpu = g_cpu_ms - g_npuatt_ms, pf_att = g_att_ms - g_npuatt_ms, pf_attn = g_npuatt_ms, pf_proc = proc_cpu_ms() - cp0;
  if (nt > 0) fprintf(stderr, "[bonsai_npu] prefill per token: NPU busy %.1f ms (attention %.1f of it; host blocked on it %.1f) | host work: DeltaNet layers %.1f ms (alpha/beta %.1f), attention layers %.1f ms, other %.1f ms | process CPU %.1f ms = %.2f cores busy on average (incl. OpenMP spin-wait)\n",
                      pf_npu / nt, pf_attn / nt, g_wait_ms / nt, (pf_cpu - pf_att) / nt, g_ab_ms / nt, pf_att / nt, (prefill - g_wait_ms - pf_cpu) / nt, pf_proc / nt, pf_proc / prefill);
  if (g_abchk) fprintf(stderr, "[bonsai_npu] BN_AB_CHECK: %ld rows, alpha/beta NPU vs CPU max abs %.3g, max rel (to row max) %.3g\n", g_abchk_n, g_abchk_err, g_abchk_rel);
  if (!toks) { fputs(chat ? "" : prompt, stdout); }
  fflush(stdout);
  if (uc_dec != uc_pf) {
    #pragma omp parallel
    set_uclamp(uc_dec);
    set_uclamp(uc_dec);
  }
  int pos = nt, ngen = 0, nh = nt, nverify = 0, nsingle = 0, nacc = 0, ndrafted = 0, nds = 0, nng = 0; double tg = now_ms(); const double cg0 = proc_cpu_ms(); g_npu_ms = 0; g_cpu_ms = 0; g_att_ms = 0; g_calls = 0; g_redo_ms = 0; g_npuatt_ms = 0;
  if (df) g_spec = 0;
  int t = sample(lg, g_nv, temp, topk, &seed);                   // next token (not yet run through the model)
  while (1) {
    if (llama_vocab_is_eog(vocab, t)) break;
    int k = llama_token_to_piece(vocab, t, piece, sizeof piece, 0, false); fwrite(piece, 1, k > 0 ? k : 0, stdout); fflush(stdout);
    tk[nh++] = t; ngen++;
    if (ngen >= npred || pos >= g_ctx) break;
    if (g_natt > 0 && !natt_reserve(pos + MAXB + 1)) { fprintf(stderr, "\n[bonsai_npu] stopped at %d positions: the next KV segment (%d MB) would take MemAvailable (%ld MB) below the floor (%d MB, BN_KV_FLOOR_MB)\n", pos, seg_mb(), mem_avail_mb(), g_kvfloor); break; }
    int d[MAXB], nd = 0, maxd = g_spec;
    if (maxd > npred - ngen) maxd = npred - ngen;
    if (maxd > g_ctx - pos - 1) maxd = g_ctx - pos - 1;
    int src = 0; if (g_ad < 0) ad_init();
    if (g_ad > 0) { nd = ad_draft(t, pos, tk, nh, d, maxd, &src); nds += src == 2; nng += src == 1; } else
    if (maxd > 0) {                                              // tiered drafter: free prompt-lookup first (needs a full-length match),
      nd = draft_ngram(tk, nh, d, maxd);                         // DSpark (~100 ms/round) only when it finds nothing
      if (nd < maxd && g_ds) { nd = ds_draft(t, pos, d, maxd); nds++; } else if (nd) nng++;
    }
    if (!nd) { forward(t, pos, lg); if (g_ds) ds_ctx(g_feat1, 1, pos); pos++; if (df) fwrite(lg, 4, g_nv, df); if (g_ad > 0) ad_note(AD_ONE, 1); t = sample(lg, g_nv, temp, topk, &seed); nsingle++; continue; }
    int ch[MAXB]; ch[0] = t; for (int i = 0; i < nd; ++i) ch[i + 1] = d[i];
    forward4m(ch, pos, nd + 1, NULL, 1); nverify++; ndrafted += nd;
    int a = 0, x;                                                // exact for a deterministic draft: sample row i, accept while it equals d[i]
    for (;;) { x = sample(g_L4 + (size_t)a * g_nv, g_nv, temp, topk, &seed); if (a < nd && x == d[a]) { ++a; continue; } break; }
    if (getenv("BN_DS_DEBUG")) {                                 // per round: anchor | drafts | target picks per row
      fprintf(stderr, "[ds] pos %d anchor %d | draft", pos, t); for (int i = 0; i < nd; ++i) fprintf(stderr, " %d", d[i]);
      fprintf(stderr, " | target"); for (int i = 0; i <= nd; ++i) { int b = 0; const float *l = g_L4 + (size_t)i * g_nv; for (int v = 1; v < g_nv; ++v) if (l[v] > l[b]) b = v; fprintf(stderr, " %d", b); }
      fprintf(stderr, " | accepted %d\n", a);
    }
    if (g_ad > 0) ad_note(src == 1 ? AD_N : nd == 1 ? AD_TWO : AD_FOUR, a + 1);
    spec_commit(a + 1, nd + 1); if (g_ds) ds_ctx(g_feat4, a + 1, pos); pos += a + 1; nacc += a;
    int stop = 0;
    for (int i = 0; i < a && !stop; ++i) {                       // accepted drafts
      if (llama_vocab_is_eog(vocab, d[i])) { stop = 1; break; }
      k = llama_token_to_piece(vocab, d[i], piece, sizeof piece, 0, false); fwrite(piece, 1, k > 0 ? k : 0, stdout); fflush(stdout);
      tk[nh++] = d[i]; if (++ngen >= npred) stop = 1;
    }
    if (stop) break;
    t = x;
  }
  double gen = now_ms() - tg, gen_proc = proc_cpu_ms() - cg0; printf("\n"); g_cpu_ms -= g_npuatt_ms; g_att_ms -= g_npuatt_ms;   // host time only (see prefill)
  if (g_ds && nverify) fprintf(stderr, "[bonsai_npu] DSpark per round: trunk %.1f ms, head (NPU) %.1f ms, markov %.1f ms (%.0f of %d tokens scored per step); context ingest %.0f ms total (prompt window + accepted rows)\n",
                               g_dtrunk_ms / nverify, g_dhead_ms / nverify, g_dmark_ms / nverify, dspark_markov_cand(g_ds), g_nv, g_dctx_ms);
  g_redo_ms += g_redo_ms_;
  ad_print();
  if (g_spec && g_ds) fprintf(stderr, "[bonsai_npu] drafts: %d rounds from prompt lookup, %d from DSpark\n", nng, nds);
  if (g_spec) fprintf(stderr, "[bonsai_npu] speculative (%s, up to %d drafts): %d verify passes (%d drafted, %d accepted = %.0f%%), %d single-token passes, %.1f tokens per pass; partial-commit redo %.0f ms\n",
                      g_ds ? "prompt lookup + DSpark" : "prompt lookup", g_spec, nverify, ndrafted, nacc, ndrafted ? 100.0 * nacc / ndrafted : 0.0, nsingle, (double)(ngen - 1) / (nverify + nsingle > 0 ? nverify + nsingle : 1), g_redo_ms);
  fprintf(stderr, "[bonsai_npu] prompt %d tok in %.2f s (%.2f tok/s; NPU %.0f ms, host work %.0f ms, process CPU %.0f ms) | gen %d tok in %.2f s (%.2f tok/s; per token NPU %.1f ms over %d calls, host work %.1f ms, process CPU %.1f ms = %.2f cores)\n",
          nt, prefill / 1e3, nt / (prefill / 1e3), pf_npu, pf_cpu, pf_proc, ngen, gen / 1e3, ngen > 1 ? (ngen - 1) / (gen / 1e3) : 0.0,
          ngen > 1 ? g_npu_ms / (ngen - 1) : 0.0, ngen > 1 ? g_calls / (ngen - 1) : 0, ngen > 1 ? g_cpu_ms / (ngen - 1) : 0.0, ngen > 1 ? gen_proc / (ngen - 1) : 0.0, gen > 0 ? gen_proc / gen : 0.0);
  fprintf(stderr, "[bonsai_npu] gen per token: DeltaNet %.1f ms, attention %.1f ms, other host %.1f ms\n", ngen > 1 ? (g_cpu_ms - g_att_ms) / (ngen - 1) : 0.0,
          ngen > 1 ? g_att_ms / (ngen - 1) : 0.0, ngen > 1 ? (gen - g_npu_ms - g_cpu_ms) / (ngen - 1) : 0.0);
  if (g_natt > 0) fprintf(stderr, "[bonsai_npu] KV: %d positions in %d segments (%d MB); MemAvailable now %ld MB -> room for ~%ld more segments (%ld positions) above the %d MB floor\n",
                          pos, g_nseg, g_nseg * seg_mb(), mem_avail_mb(), (mem_avail_mb() - g_kvfloor) / seg_mb(), (mem_avail_mb() - g_kvfloor) / seg_mb() * SEG, g_kvfloor);
  if (df) fclose(df);
  for (int il = 0; il < NL; ++il) { if (g_dumpy[il]) fclose(g_dumpy[il]); if (g_dumpa[il]) fclose(g_dumpa[il]); }
  return 0;
}
