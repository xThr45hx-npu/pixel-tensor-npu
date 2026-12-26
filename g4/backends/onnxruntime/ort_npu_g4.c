// ort_npu_g4.c — ONNX Runtime execution provider for finished Tensor G3/G4 NPU programs, on libnpu_g4. No LiteRT.
// It takes the EPContext nodes of a model (com.microsoft, ONNX Runtime's own kind of node for programs that are compiled already):
// embed_mode 0: ep_cache_context is a file next to the model; 1: the program itself. Everything else stays with the other providers.
// Load it with RegisterExecutionProviderLibrary, or pass its device to SessionOptionsAppendExecutionProvider_V2 (run_onnx.c shows both).
#include "g4_program.h"
#include <onnxruntime_c_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define EP "TensorNpuG4"
#define OUT __attribute__((visibility("default")))

static const OrtApi *A; static const OrtEpApi *E;
static OrtStatus *fail(const char *a, const char *b) { char m[600]; snprintf(m, sizeof m, EP ": %s%s%s", a, b ? ": " : "", b ? b : ""); return A->CreateStatus(ORT_EP_FAIL, m); }
#define TRY(x) do { OrtStatus *s_ = (x); if (s_) return s_; } while (0)

// ---------------------------------------------------------------- one finished program
typedef struct { OrtNodeComputeInfo base; g4p *p; } prog;
static const ONNXTensorElementDataType KIND[] = { [G4P_F32] = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, [G4P_F16] = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, [G4P_I8] = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8,
  [G4P_U8] = ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, [G4P_I32] = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, [G4P_I16] = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16 };
static OrtStatus *ORT_API_CALL state_new(OrtNodeComputeInfo *i, OrtNodeComputeContext *c, void **s) { (void)c; *s = i; return NULL; }
static void ORT_API_CALL state_free(OrtNodeComputeInfo *i, void *s) { (void)i; (void)s; }
static OrtStatus *ORT_API_CALL compute(OrtNodeComputeInfo *info, void *s, OrtKernelContext *k) {
  (void)s; g4p *p = ((prog *)info)->p; const void *in[64]; void *out[64]; size_t ni, no; TRY(A->KernelContext_GetInputCount(k, &ni)); TRY(A->KernelContext_GetOutputCount(k, &no));
  if ((int)ni != g4p_nin(p) || (int)no != g4p_nout(p) || ni > 64 || no > 64) return fail("the node has another number of inputs or outputs than the program", NULL);
  for (size_t i = 0; i < ni; i++) {
    const OrtValue *v = NULL; TRY(A->KernelContext_GetInput(k, i, &v)); size_t n = 0; OrtTensorTypeAndShapeInfo *t; ONNXTensorElementDataType e; if (!v) return fail("missing input", g4p_in(p, (int)i)->name);
    TRY(A->GetTensorTypeAndShape(v, &t)); OrtStatus *st = A->GetTensorElementType(t, &e); if (!st) st = A->GetTensorShapeElementCount(t, &n); A->ReleaseTensorTypeAndShapeInfo(t); if (st) return st;
    const g4p_io *q = g4p_in(p, (int)i); size_t want = 1; for (int d = 0; d < q->rank; d++) want *= (size_t)q->shape[d];
    if (e != KIND[q->type] || n != want) return fail("wrong type or size of input", q->name);
    TRY(A->GetTensorData(v, &in[i]));
  }
  for (size_t i = 0; i < no; i++) { const g4p_io *q = g4p_out(p, (int)i); OrtValue *v = NULL; TRY(A->KernelContext_GetOutput(k, i, q->shape, (size_t)q->rank, &v)); if (!v) return fail("no output", q->name); TRY(A->GetTensorMutableData(v, &out[i])); }
  return g4p_run(p, in, out) ? fail("run", g4p_error()) : NULL;
}

// ---------------------------------------------------------------- the provider
static const char *ORT_API_CALL ep_name(const OrtEp *e) { (void)e; return EP; }
static OrtStatus *attr(const OrtNode *n, const char *key, OrtOpAttrType want, void *buf, size_t cap, size_t *len) {   // *len 0: not there
  *len = 0; const OrtOpAttr *a = NULL; OrtStatus *s = A->Node_GetAttributeByName(n, key, &a); if (s) { A->ReleaseStatus(s); return NULL; } if (!a) return NULL;
  OrtOpAttrType t; TRY(A->OpAttr_GetType(a, &t)); if (t != want) return NULL;
  return A->ReadOpAttr(a, t, buf, cap, len);
}
static int ours(const OrtNode *n) {   // an EPContext node of this provider (or one that does not say whose it is)
  const char *op = NULL, *dom = NULL; char src[64] = ""; size_t l = 0; OrtStatus *s = A->Node_GetOperatorType(n, &op); if (!s) s = A->Node_GetDomain(n, &dom);
  if (!s && op && !strcmp(op, "EPContext") && dom && !strcmp(dom, "com.microsoft")) { s = attr(n, "source", ORT_OP_ATTR_STRING, src, sizeof src - 1, &l); if (!s) return !src[0] || !strncmp(src, EP, strlen(EP)); }
  if (s) A->ReleaseStatus(s);
  return 0;
}
static OrtStatus *ORT_API_CALL capability(OrtEp *e, const OrtGraph *g, OrtEpGraphSupportInfo *info) {
  (void)e; size_t n = 0; TRY(A->Graph_GetNumNodes(g, &n)); const OrtNode **v = calloc(n + 1, sizeof *v); if (!v) return fail("out of memory", NULL);
  OrtStatus *s = A->Graph_GetNodes(g, v, n);
  for (size_t i = 0; i < n && !s; i++) if (ours(v[i])) { OrtNodeFusionOptions o = { .ort_version_supported = ORT_API_VERSION }; s = E->EpGraphSupportInfo_AddNodesToFuse(info, &v[i], 1, &o); }
  free(v); return s;
}
static OrtStatus *load(const OrtGraph *g, prog *p) {
  size_t n = 0; TRY(A->Graph_GetNumNodes(g, &n)); if (n != 1) return fail("expected one EPContext node", NULL);
  const OrtNode *nd; TRY(A->Graph_GetNodes(g, &nd, 1)); int64_t embed = 1; size_t l = 0; TRY(attr(nd, "embed_mode", ORT_OP_ATTR_INT, &embed, sizeof embed, &l));   // 1 is the standard's default
  const OrtOpAttr *a = NULL; TRY(A->Node_GetAttributeByName(nd, "ep_cache_context", &a)); if (!a) return fail("the node has no ep_cache_context", NULL);
  size_t cap = 0; OrtStatus *s = A->ReadOpAttr(a, ORT_OP_ATTR_STRING, NULL, 0, &cap); if (s) A->ReleaseStatus(s);
  if (!cap) return fail("empty ep_cache_context", NULL);
  char *b = malloc(cap + 1); if (!b) return fail("out of memory", NULL);
  s = A->ReadOpAttr(a, ORT_OP_ATTR_STRING, b, cap, &cap); if (s) { free(b); return s; } b[cap] = 0;
  if (embed) p->p = g4p_load(b, cap);
  else {
    const ORTCHAR_T *mp = NULL; char path[4096]; s = A->Graph_GetModelPath(g, &mp); if (s) { free(b); return s; }
    const char *sl = mp ? strrchr(mp, '/') : NULL;
    if (b[0] == '/' || strstr(b, "..")) { s = fail("ep_cache_context has to be a file below the model's folder", b); free(b); return s; }
    snprintf(path, sizeof path, "%.*s%s", sl ? (int)(sl - mp + 1) : 0, mp ? mp : "", b); p->p = g4p_load_file(path);
  }
  free(b); return p->p ? NULL : fail("load", g4p_error());
}
static void ORT_API_CALL release_infos(OrtEp *e, OrtNodeComputeInfo **v, size_t n) { (void)e; for (size_t i = 0; i < n; i++) if (v[i]) { g4p_free(((prog *)v[i])->p); free(v[i]); } }
static OrtStatus *ORT_API_CALL compile(OrtEp *e, const OrtGraph **g, const OrtNode **f, size_t n, OrtNodeComputeInfo **out, OrtNode **ctx) {
  (void)e; (void)f; (void)ctx;
  for (size_t i = 0; i < n; i++) {
    prog *p = calloc(1, sizeof *p); if (!p) return fail("out of memory", NULL);
    p->base = (OrtNodeComputeInfo){ .ort_version_supported = ORT_API_VERSION, .CreateState = state_new, .Compute = compute, .ReleaseState = state_free };
    OrtStatus *s = load(g[i], p); if (s) { free(p); return s; }
    out[i] = &p->base;
  }
  return NULL;
}

// ---------------------------------------------------------------- the factory. ONNX Runtime calls more of these than it says are needed, so none is left empty
static const char *ORT_API_CALL f_name(const OrtEpFactory *f) { (void)f; return EP; }
static const char *ORT_API_CALL f_vendor(const OrtEpFactory *f) { (void)f; return "libnpu_g4"; }
static uint32_t ORT_API_CALL f_vendor_id(const OrtEpFactory *f) { (void)f; return 0x18d1; }   // Google, whose NPU it is
static const char *ORT_API_CALL f_version(const OrtEpFactory *f) { (void)f; return "1.0.0"; }
static OrtHardwareDevice *own;                                                                // Android's ONNX Runtime does not find the NPU by itself
static OrtStatus *ORT_API_CALL f_devices(OrtEpFactory *f, const OrtHardwareDevice *const *hw, size_t n, OrtEpDevice **out, size_t max, size_t *got) {
  *got = 0; if (!max) return NULL;
  const OrtHardwareDevice *d = NULL; for (size_t i = 0; i < n; i++) if (A->HardwareDevice_Type(hw[i]) == OrtHardwareDeviceType_NPU) d = hw[i];
  if (!d) { if (!own) TRY(E->CreateHardwareDevice(OrtHardwareDeviceType_NPU, 0x18d1, 0, "Google", NULL, &own)); d = own; }
  TRY(E->CreateEpDevice(f, d, NULL, NULL, &out[0])); *got = 1; return NULL;
}
static OrtStatus *ORT_API_CALL f_create(OrtEpFactory *f, const OrtHardwareDevice *const *d, const OrtKeyValuePairs *const *m, size_t n, const OrtSessionOptions *o, const OrtLogger *l, OrtEp **ep) {
  (void)f; (void)d; (void)m; (void)n; (void)o; (void)l; OrtEp *e = calloc(1, sizeof *e); if (!e) return fail("out of memory", NULL);
  e->ort_version_supported = ORT_API_VERSION; e->GetName = ep_name; e->GetCapability = capability; e->Compile = compile; e->ReleaseNodeComputeInfos = release_infos; *ep = e; return NULL;
}
static void ORT_API_CALL f_release(OrtEpFactory *f, OrtEp *e) { (void)f; free(e); }
static OrtStatus *ORT_API_CALL f_compat(OrtEpFactory *f, const OrtHardwareDevice *const *d, size_t n, const char *c, OrtCompiledModelCompatibility *r) { (void)f; (void)d; (void)n; (void)c; *r = OrtCompiledModelCompatibility_EP_NOT_APPLICABLE; return NULL; }
static OrtStatus *ORT_API_CALL f_alloc(OrtEpFactory *f, const OrtMemoryInfo *m, const OrtKeyValuePairs *o, OrtAllocator **a) { (void)f; (void)m; (void)o; *a = NULL; return NULL; }
static void ORT_API_CALL f_free(OrtEpFactory *f, OrtAllocator *a) { (void)f; (void)a; }
static OrtStatus *ORT_API_CALL f_transfer(OrtEpFactory *f, OrtDataTransferImpl **t) { (void)f; *t = NULL; return NULL; }
static bool ORT_API_CALL f_streams(const OrtEpFactory *f) { (void)f; return false; }
static OrtStatus *ORT_API_CALL f_stream(OrtEpFactory *f, const OrtMemoryDevice *d, const OrtKeyValuePairs *o, OrtSyncStreamImpl **s) { (void)f; (void)d; (void)o; *s = NULL; return NULL; }

OUT OrtStatus *CreateEpFactories(const char *name, const OrtApiBase *base, const OrtLogger *log, OrtEpFactory **out, size_t max, size_t *n) {
  (void)name; (void)log; *n = 0; A = base->GetApi(ORT_API_VERSION);
  if (!A) { fprintf(stderr, EP ": built for ONNX Runtime API %d, this one (%s) is older\n", ORT_API_VERSION, base->GetVersionString()); return NULL; }
  E = A->GetEpApi(); if (!max) return fail("no room for the factory", NULL);
  OrtEpFactory *f = calloc(1, sizeof *f); if (!f) return fail("out of memory", NULL);
  f->ort_version_supported = ORT_API_VERSION; f->GetName = f_name; f->GetVendor = f_vendor; f->GetVendorId = f_vendor_id; f->GetVersion = f_version; f->GetSupportedDevices = f_devices; f->CreateEp = f_create; f->ReleaseEp = f_release;
  f->ValidateCompiledModelCompatibilityInfo = f_compat; f->CreateAllocator = f_alloc; f->ReleaseAllocator = f_free; f->CreateDataTransfer = f_transfer; f->IsStreamAware = f_streams; f->CreateSyncStreamForDevice = f_stream;
  out[0] = f; *n = 1; return NULL;
}
OUT OrtStatus *ReleaseEpFactory(OrtEpFactory *f) { if (own) { E->ReleaseHardwareDevice(own); own = NULL; } free(f); return NULL; }
