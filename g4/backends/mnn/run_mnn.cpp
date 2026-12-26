// run_mnn PLUGIN.so MODEL.mnn OUTDIR IN0.bin [IN1.bin ..] : run the model on the NPU through MNN's Interpreter, write OUTDIR/out0.bin .. RUNS=n repeats it and prints the time
#include <MNN/Interpreter.hpp>
#include <MNN/Tensor.hpp>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <vector>
int main(int c, char **v) {
  if (c < 5) { fprintf(stderr, "usage: %s PLUGIN.so MODEL.mnn OUTDIR IN0.bin [IN1.bin ..]\n", v[0]); return 1; }
  if (!dlopen(v[1], RTLD_NOW | RTLD_GLOBAL)) { fprintf(stderr, "%s\n", dlerror()); return 1; }
  std::string m = v[2]; size_t sl = m.rfind('/'); std::string dir = sl == std::string::npos ? "." : m.substr(0, sl);
  setenv("TENSOR_NPU_DIR", dir.c_str(), 0);
  std::shared_ptr<MNN::Interpreter> net(MNN::Interpreter::createFromFile(m.c_str())); if (!net) return 1;
  MNN::ScheduleConfig cfg; cfg.type = MNN_FORWARD_CPU; cfg.numThread = 1;   // MNN's CPU backend only hands the tensors to the plug-in
  auto *s = net->createSession(cfg); if (!s) return 1;
  for (int i = 4; i < c; i++) {
    // inputs in the order of the program: by the name in the file, "NAME=file.bin", or the only one
    std::string a = v[i], name; size_t e = a.find('='); if (e != std::string::npos) { name = a.substr(0, e); a = a.substr(e + 1); }
    MNN::Tensor *t = net->getSessionInput(s, name.empty() ? nullptr : name.c_str()); if (!t) { fprintf(stderr, "no input %s\n", name.c_str()); return 1; }
    FILE *f = fopen(a.c_str(), "rb"); if (!f) { perror(a.c_str()); return 1; }
    size_t n = fread(t->host<void>(), 1, (size_t)t->size(), f); fclose(f); fprintf(stderr, "in  %s, %zu of %d bytes\n", name.c_str(), n, t->size()); if (n != (size_t)t->size()) return 1;
  }
  int runs = getenv("RUNS") ? atoi(getenv("RUNS")) : 1; double sum = 0;
  for (int k = 0; k <= runs; k++) { auto a = std::chrono::steady_clock::now(); if (net->runSession(s) != MNN::NO_ERROR) return 1; if (k) sum += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count(); }   // the first one warms up
  fprintf(stderr, "%d runs, %.1f ms each\n", runs, sum / runs); int i = 0;
  for (auto &o : net->getSessionOutputAll(s)) { std::string p = std::string(v[3]) + "/out" + std::to_string(i++) + ".bin"; FILE *f = fopen(p.c_str(), "wb"); if (!f || fwrite(o.second->host<void>(), 1, (size_t)o.second->size(), f) != (size_t)o.second->size()) return 1; fclose(f); }
  return 0;
}
