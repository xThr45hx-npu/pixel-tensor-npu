// run_pte MODEL.pte OUTDIR IN0.bin [IN1.bin ..] : run the method "forward" on the NPU through ExecuTorch's Module, write OUTDIR/out0.bin .. RUNS=n repeats it and prints the time
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <executorch/extension/module/module.h>
#include <executorch/extension/tensor/tensor.h>
#include <string>
#include <vector>
using namespace executorch::extension;
int main(int c, char **v) {
  if (c < 4) { fprintf(stderr, "usage: %s MODEL.pte OUTDIR IN0.bin [IN1.bin ..]\n", v[0]); return 1; }
  Module m(v[1], Module::LoadMode::Mmap); auto e = m.load_forward(); if (e != executorch::runtime::Error::Ok) { fprintf(stderr, "load: error 0x%x\n", (unsigned)e); return 1; }
  auto meta = m.method_meta("forward"); if (!meta.ok() || (int)meta->num_inputs() != c - 3) { fprintf(stderr, "the method has %zu inputs\n", meta.ok() ? meta->num_inputs() : 0); return 1; }
  std::vector<std::vector<char>> b(c - 3); std::vector<TensorPtr> t; std::vector<executorch::runtime::EValue> in;
  for (int i = 0; i < c - 3; i++) {
    auto k = meta->input_tensor_meta(i); FILE *f = fopen(v[3 + i], "rb"); if (!f || !k.ok()) { perror(v[3 + i]); return 1; }
    b[i].resize(k->nbytes()); size_t n = fread(b[i].data(), 1, b[i].size(), f); fclose(f); fprintf(stderr, "in  %d, %zu of %zu bytes\n", i, n, b[i].size()); if (n != b[i].size()) return 1;
    std::vector<executorch::aten::SizesType> s(k->sizes().begin(), k->sizes().end()); t.push_back(make_tensor_ptr(s, b[i].data(), k->scalar_type())); in.emplace_back(*t.back());
  }
  int runs = getenv("RUNS") ? atoi(getenv("RUNS")) : 1; double sum = 0;
  for (int k = 0; k <= runs; k++) {
    auto a = std::chrono::steady_clock::now(); auto r = m.forward(in); if (!r.ok()) { fprintf(stderr, "run: error 0x%x\n", (unsigned)r.error()); return 1; }
    if (k) sum += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();   // the first one warms up
    if (k == runs) for (size_t i = 0; i < r->size(); i++) { auto o = r->at(i).toTensor(); std::string p = std::string(v[2]) + "/out" + std::to_string(i) + ".bin"; FILE *f = fopen(p.c_str(), "wb"); if (!f || fwrite(o.const_data_ptr(), 1, o.nbytes(), f) != o.nbytes()) return 1; fclose(f); }
  }
  fprintf(stderr, "%d runs, %.1f ms each\n", runs, sum / runs); return 0;
}
