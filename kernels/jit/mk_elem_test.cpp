// TEST ONLY: mk_elem_test TEMPLATE OUT KIND : one program that does y = a * b (mul), y = silu(a) (silu), y = silu(a) * b (swiglu) for 32,768 values per pass. Inputs a, b one after the other in the input buffer, 131,072 B each.
#include <sys/stat.h>
#include <fstream>
#include "elem.hpp"
#include "patch_desc.hpp"
using namespace jit;
static Bytes load(const std::string &p) { std::ifstream i(p, std::ios::binary); need(bool(i), "cannot read file"); return Bytes(std::istreambuf_iterator<char>(i), {}); }
static void save(const std::string &p, const Bytes &b) { std::ofstream o(p, std::ios::binary); o.write(reinterpret_cast<const char *>(b.data()), long(b.size())); need(bool(o), "cannot write file"); }
static void wr(Bytes &b, size_t o, uint32_t v) { memcpy(b.data() + o, &v, 4); }
static Bytes pack(const Bytes &head, const std::vector<Bytes> &c) { const uint32_t n = uint32_t(c.size()); Bytes o(0x2c + 4 * n, 0); memcpy(o.data(), head.data(), 0x2c); wr(o, 0x14, 0x1c); wr(o, 0x18, n);
  for (uint32_t i = 0; i < n; ++i) { while (o.size() % 16) o.push_back(0); const size_t e = o.size(); wr(o, 0x2c + 4 * i, uint32_t(e - 0x2c)); o.resize(e + 16, 0); while (o.size() % 64) o.push_back(0); wr(o, e, 12); wr(o, e + 4, uint32_t(o.size() - e)); wr(o, e + 8, uint32_t(c[i].size())); o.insert(o.end(), c[i].begin(), c[i].end()); }
  while (o.size() % 64) o.push_back(0); o.resize(o.size() + 32, 0); return o; }
int main(int argc, char **v) { try { need(argc == 4, "usage: mk_elem_test TEMPLATE OUT mul|silu|swiglu"); mkdir(v[2], 0755); const std::string t = v[1], o = v[2], k = v[3]; Elem g;
    g.start();
    g.load(1, 0); g.load(2, 1); if (k != "mul") g.load(3, 2);                                   // third input: ones, for the curve
    if (k == "mul") g.mul(slot(0), slot(1), OUT, true, false, 0);
    else { g.silu_table(0xf); if (k == "silu") g.mul(slot(0), slot(2), OUT, true, true, 0xc139999a); else { g.mul(slot(0), slot(2), slot(3), false, true, 0xc139999a); g.mul(slot(3), slot(1), OUT, true, false, 0); } }
    g.store(20); const Bytes p2 = pack(load(t + "/p2.bin"), g.chunks); save(o + "/p2.bin", p2); Bytes d = load(t + "/desc.bin"); ft_desc::patch_desc(d, 16u * TOP + 512u, uint32_t(p2.size()), 16u); save(o + "/desc.bin", d);
    printf("%s: %zu chunks:", k.c_str(), g.chunks.size()); for (auto &c : g.chunks) printf(" %zu", c.size()); puts(""); return 0; } catch (const std::exception &e) { fprintf(stderr, "%s\n", e.what()); return 1; } }
