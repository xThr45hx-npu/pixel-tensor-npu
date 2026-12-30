// Puts blocks (chunk lists of elem.hpp and g6_gemm_gen.hpp) into one NPU program folder: p2.bin and desc.bin are written here, p0.bin (jit_p0.c in the shell of exprot_m16) is made once by build_p0.sh.
#pragma once
#include <sys/stat.h>
#include <fstream>
#include "elem.hpp"
#include "patch_desc.hpp"
namespace jit {
inline Bytes slurp(const std::string &p) { std::ifstream i(p, std::ios::binary); need(bool(i), ("cannot read " + p).c_str()); return Bytes(std::istreambuf_iterator<char>(i), {}); }
inline void spit(const std::string &p, const Bytes &b) { std::ofstream o(p, std::ios::binary); o.write(reinterpret_cast<const char *>(b.data()), long(b.size())); need(bool(o), ("cannot write " + p).c_str()); }
struct Program { std::vector<Bytes> chunks; uint32_t narrow = 0;
  uint32_t add(const std::vector<Bytes> &c, uint32_t top) { const uint32_t f = uint32_t(chunks.size()); chunks.insert(chunks.end(), c.begin(), c.end()); if (top > narrow) narrow = top; return f; }   // returns the first chunk of the block
  void write(const std::string &shell, const std::string &dir) const { mkdir(dir.c_str(), 0755); const Bytes head = slurp(shell + "/p2.bin"); const uint32_t n = uint32_t(chunks.size()); Bytes o(0x2c + 4 * n, 0); memcpy(o.data(), head.data(), 0x2c); auto wr = [&](size_t at, uint32_t v) { memcpy(o.data() + at, &v, 4); }; wr(0x14, 0x1c); wr(0x18, n);
    for (uint32_t i = 0; i < n; ++i) { while (o.size() % 16) o.push_back(0); const size_t e = o.size(); wr(0x2c + 4 * i, uint32_t(e - 0x2c)); o.resize(e + 16, 0); while (o.size() % 64) o.push_back(0); wr(e, 12); wr(e + 4, uint32_t(o.size() - e)); wr(e + 8, uint32_t(chunks[i].size())); o.insert(o.end(), chunks[i].begin(), chunks[i].end()); }
    while (o.size() % 64) o.push_back(0); o.resize(o.size() + 32, 0); spit(dir + "/p2.bin", o); Bytes d = slurp(shell + "/desc.bin"); ft_desc::patch_desc(d, 16u * narrow + 512u, uint32_t(o.size()), 16u); spit(dir + "/desc.bin", d); }
};
}  // namespace jit
