// run_onnx PLUGIN.so MODEL.onnx OUTDIR IN0.bin [IN1.bin ..] : run the model on the NPU through ONNX Runtime, write OUTDIR/out0.bin ..
// RUNS=n repeats it and prints the time. ONNX Runtime's own CPU provider is not allowed to help (session.disable_cpu_ep_fallback).
#include <onnxruntime_c_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
static const OrtApi *A;
#define DO(x) do { OrtStatus *s_ = (x); if (s_) { fprintf(stderr, "%s\n", A->GetErrorMessage(s_)); return 1; } } while (0)
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
static void *file(const char *p, size_t *n) { FILE *f = fopen(p, "rb"); if (!f) { perror(p); exit(1); } fseek(f, 0, SEEK_END); *n = (size_t)ftell(f); rewind(f); void *b = malloc(*n + 1); if (fread(b, 1, *n, f) != *n) exit(1); fclose(f); return b; }
int main(int c, char **v) {
  if (c < 5) { fprintf(stderr, "usage: %s PLUGIN.so MODEL.onnx OUTDIR IN0.bin [IN1.bin ..]\n", v[0]); return 1; }
  A = OrtGetApiBase()->GetApi(ORT_API_VERSION); OrtEnv *env; OrtSessionOptions *o; OrtSession *s; OrtAllocator *al; OrtMemoryInfo *mi;
  DO(A->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "run_onnx", &env)); DO(A->RegisterExecutionProviderLibrary(env, "TensorNpuG4", v[1]));
  const OrtEpDevice *const *d, *npu = NULL; size_t nd; DO(A->GetEpDevices(env, &d, &nd)); for (size_t i = 0; i < nd; i++) if (!strcmp(A->EpDevice_EpName(d[i]), "TensorNpuG4")) npu = d[i];
  if (!npu) { fprintf(stderr, "the plug-in offers no device\n"); return 1; }
  DO(A->CreateSessionOptions(&o)); DO(A->AddSessionConfigEntry(o, "session.disable_cpu_ep_fallback", "1")); DO(A->SessionOptionsAppendExecutionProvider_V2(o, env, &npu, 1, NULL, NULL, 0));
  double t = now(); DO(A->CreateSession(env, v[2], o, &s)); fprintf(stderr, "session ready in %.0f ms\n", now() - t);
  DO(A->GetAllocatorWithDefaultOptions(&al)); DO(A->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mi)); size_t ni, no; DO(A->SessionGetInputCount(s, &ni)); DO(A->SessionGetOutputCount(s, &no));
  if ((int)ni != c - 4 || no > 16 || ni > 16) { fprintf(stderr, "the model has %zu inputs\n", ni); return 1; }
  char *in[16], *on[16]; OrtValue *iv[16], *ov[16] = { 0 };
  for (size_t i = 0; i < ni; i++) {
    OrtTypeInfo *ti; const OrtTensorTypeAndShapeInfo *si; ONNXTensorElementDataType e; size_t r, n; int64_t dim[8]; void *b = file(v[4 + i], &n);
    DO(A->SessionGetInputName(s, i, al, &in[i])); DO(A->SessionGetInputTypeInfo(s, i, &ti)); DO(A->CastTypeInfoToTensorInfo(ti, &si)); DO(A->GetTensorElementType(si, &e)); DO(A->GetDimensionsCount(si, &r)); DO(A->GetDimensions(si, dim, r));
    DO(A->CreateTensorWithDataAsOrtValue(mi, b, n, dim, r, e, &iv[i])); fprintf(stderr, "in  %s, %zu bytes\n", in[i], n); A->ReleaseTypeInfo(ti);
  }
  for (size_t i = 0; i < no; i++) DO(A->SessionGetOutputName(s, i, al, &on[i]));
  int runs = getenv("RUNS") ? atoi(getenv("RUNS")) : 1; double sum = 0;
  for (int k = 0; k <= runs; k++) { for (size_t i = 0; i < no; i++) if (ov[i]) { A->ReleaseValue(ov[i]); ov[i] = NULL; } t = now(); DO(A->Run(s, NULL, (const char *const *)in, (const OrtValue *const *)iv, ni, (const char *const *)on, no, ov)); if (k) sum += now() - t; }   // the first one warms up
  fprintf(stderr, "%d runs, %.1f ms each\n", runs, sum / runs);
  for (size_t i = 0; i < no; i++) { char p[4096]; void *b; size_t n; DO(A->GetTensorMutableData(ov[i], &b)); DO(A->GetTensorSizeInBytes(ov[i], &n)); snprintf(p, sizeof p, "%s/out%zu.bin", v[3], i); FILE *f = fopen(p, "wb"); if (!f || fwrite(b, 1, n, f) != n) { perror(p); return 1; } fclose(f); }
  A->ReleaseSession(s); A->ReleaseSessionOptions(o); DO(A->UnregisterExecutionProviderLibrary(env, "TensorNpuG4")); A->ReleaseEnv(env); return 0;
}
