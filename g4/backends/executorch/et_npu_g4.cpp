// et_npu_g4.cpp — ExecuTorch backend for finished Tensor G3/G4 NPU programs, on libnpu_g4. No LiteRT.
// A method calls it with one delegate named TensorNpuG4, whose data is the program itself (wrap.py --pte makes such a file). Linked into the
// program (with --whole-archive if it sits in a static library) it registers itself.
#include "g4_program.h"
#include <executorch/runtime/backend/interface.h>
#include <executorch/runtime/core/error.h>
#include <executorch/runtime/core/evalue.h>
using namespace executorch::runtime;
using executorch::aten::ScalarType;
namespace {
ScalarType type_of(g4p_type t) {
  switch (t) { case G4P_F16: return ScalarType::Half; case G4P_I8: return ScalarType::Char; case G4P_U8: return ScalarType::Byte; case G4P_I32: return ScalarType::Int; case G4P_I16: return ScalarType::Short; default: return ScalarType::Float; }
}
class TensorNpuG4 final : public BackendInterface {
 public:
  bool is_available() const override { return true; }
  Result<DelegateHandle *> init(BackendInitContext &, FreeableBuffer *data, ArrayRef<CompileSpec>) const override {
    g4p *p = g4p_load(data->data(), data->size()); data->Free();   // the program is in NPU memory now
    if (!p) { ET_LOG(Error, "TensorNpuG4: %s", g4p_error()); return Error::DelegateInvalidCompatibility; }
    return reinterpret_cast<DelegateHandle *>(p);
  }
  Error execute(BackendExecutionContext &, DelegateHandle *h, Span<EValue *> a) const override {   // a: inputs, then outputs
    g4p *p = reinterpret_cast<g4p *>(h); const void *in[64]; void *out[64]; const int ni = g4p_nin(p), no = g4p_nout(p);
    ET_CHECK_OR_RETURN_ERROR(a.size() == (size_t)(ni + no) && ni <= 64 && no <= 64, InvalidArgument, "TensorNpuG4: the program has %d inputs and %d outputs, the call has %zu", ni, no, a.size());
    for (int i = 0; i < ni + no; i++) {
      const g4p_io *q = i < ni ? g4p_in(p, i) : g4p_out(p, i - ni);
      ET_CHECK_OR_RETURN_ERROR(a[i]->isTensor(), InvalidArgument, "TensorNpuG4: %s is not a tensor", q->name);
      auto t = a[i]->toTensor();
      ET_CHECK_OR_RETURN_ERROR(t.scalar_type() == type_of(q->type) && t.nbytes() == q->size, InvalidArgument, "TensorNpuG4: wrong type or size of %s", q->name);
      if (i < ni) in[i] = t.const_data_ptr(); else out[i - ni] = t.mutable_data_ptr();
    }
    ET_CHECK_OR_RETURN_ERROR(!g4p_run(p, in, out), DelegateInvalidHandle, "TensorNpuG4: %s", g4p_error());
    return Error::Ok;
  }
  void destroy(DelegateHandle *h) const override { g4p_free(reinterpret_cast<g4p *>(h)); }
};
TensorNpuG4 backend;
const auto registered = register_backend({"TensorNpuG4", &backend});
}  // namespace
