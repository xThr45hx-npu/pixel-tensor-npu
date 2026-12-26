// mnn_npu_g4.cpp — finished Tensor G3/G4 NPU programs as a step of an MNN model, on libnpu_g4. No LiteRT.
// MNN's own way for steps it does not know: a Plugin op, here of type TensorNpuG4 (wrap.py --mnn makes the model). MNN has to be built with
// -DMNN_WITH_PLUGIN=ON. Load this library (link it or dlopen it) before the model.
// The program file is looked for in the folder given with setExternalPath(dir, EXTERNAL_NPU_FILE_DIR), else in $TENSOR_NPU_DIR, else where the program runs.
#include "g4_program.h"
#include <MNN/ErrorCode.hpp>
#include <MNN/plugin/PluginKernel.hpp>
#include <MNN/plugin/PluginShapeInference.hpp>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
namespace {
using namespace MNN;
using namespace MNN::plugin;
halide_type_t type_of(int t) {   // MNN's DataType
  switch (t) { case DataType_DT_INT32: return halide_type_of<int32_t>(); case DataType_DT_UINT8: return halide_type_of<uint8_t>(); case DataType_DT_INT16: return halide_type_of<int16_t>();
    case DataType_DT_INT8: return halide_type_of<int8_t>(); default: return halide_type_of<float>(); }
}
class Shape : public InferShapeKernel {
 public:
  bool compute(InferShapeContext *c) override {
    for (size_t i = 0; i < c->outputs().size(); i++) {
      const Attribute *a = c->getAttr("out" + std::to_string(i));
      if (!a || !a->list() || !a->list()->i()) { fprintf(stderr, "TensorNpuG4: the model does not say the shape of output %zu\n", i); return false; }
      auto &b = c->output((int)i)->buffer(); b.dimensions = (int)a->list()->i()->size(); b.type = type_of(a->i());
      for (int d = 0; d < b.dimensions; d++) b.dim[d].extent = a->list()->i()->Get(d);
    }
    return true;
  }
};
class Run : public CPUComputeKernel {
 public:
  ~Run() override { g4p_free(p); }
  bool init(CPUKernelContext *c) override {   // MNN does not look at the result, so compute() checks again
    const Attribute *a = c->getAttr("program"); if (!a || !a->s()) { fprintf(stderr, "TensorNpuG4: the model names no program\n"); return false; }
    std::string f = a->s()->str(), dir = c->dir_path(); if ((dir.empty() || dir == ".") && getenv("TENSOR_NPU_DIR")) dir = getenv("TENSOR_NPU_DIR");   // "." is MNN's default
    if (f.empty() || f[0] == '/' || f.find("..") != std::string::npos) { fprintf(stderr, "TensorNpuG4: %s is not a file name inside the model's folder\n", f.c_str()); return false; }
    if (!dir.empty()) f = dir + "/" + f;
    if (!(p = g4p_load_file(f.c_str()))) fprintf(stderr, "TensorNpuG4: %s\n", g4p_error());
    return p != nullptr;
  }
  bool compute(CPUKernelContext *c) override {
    const void *in[64]; void *out[64]; size_t ni = c->inputs().size(), no = c->outputs().size(); if (!p) return false;
    if ((int)ni != g4p_nin(p) || (int)no != g4p_nout(p) || ni > 64 || no > 64) { fprintf(stderr, "TensorNpuG4: the model has another number of inputs or outputs than the program\n"); return false; }
    for (size_t i = 0; i < ni; i++) { const Tensor *t = c->input((int)i); if ((size_t)t->size() != g4p_in(p, (int)i)->size) { fprintf(stderr, "TensorNpuG4: wrong size of input %s\n", g4p_in(p, (int)i)->name); return false; } in[i] = t->host<void>(); }
    for (size_t i = 0; i < no; i++) { Tensor *t = c->output((int)i); if ((size_t)t->size() != g4p_out(p, (int)i)->size) { fprintf(stderr, "TensorNpuG4: wrong size of output %s\n", g4p_out(p, (int)i)->name); return false; } out[i] = t->host<void>(); }
    if (g4p_run(p, in, out)) { fprintf(stderr, "TensorNpuG4: %s\n", g4p_error()); return false; }
    return true;
  }
 private:
  g4p *p = nullptr;
};
REGISTER_PLUGIN_OP(TensorNpuG4, Shape);
REGISTER_PLUGIN_COMPUTE_KERNEL(TensorNpuG4, Run);
}  // namespace
