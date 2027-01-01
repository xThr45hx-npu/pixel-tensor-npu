// ggml-g6graph.cpp: llama.cpp on the Tensor G6, a whole graph as one NPU call: word lookup, every layer, attention over llama.cpp's own cache, the scores. Translates ggml's graph into the steps of backends/pytorch/g6_graph.h, which writes the NPU's
// instructions while the model loads (the same engine as for JAX and PyTorch). Nothing is calculated on the CPU: an operation that is not built stops the program with its name (G6NPU_ALLOW_CPU=1: llama.cpp's CPU code does it, with a message).
// Loaded by an unmodified llama.cpp: GGML_BACKEND_PATH=.../libggml-g6graph.so. Built against the headers of the same llama.cpp version (build.sh).
#include <dlfcn.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>
#include "ggml-backend-impl.h"
#include "ggml-impl.h"
extern "C" {
#include "../pytorch/g6_graph.h"
}
namespace {
#define LOG(...) do { fprintf(stderr, "g6graph: " __VA_ARGS__); fputc('\n', stderr); } while (0)
typedef const ggml_tensor * T;
std::string fmt(const char * f, ...) { char b[1200]; va_list a; va_start(a, f); vsnprintf(b, sizeof b, f, a); va_end(a); return b; }
bool env(const char * n, bool d = false);
bool checking() { static const bool c = env("G6NPU_CHECK"); return c; }   // keep every value of a graph and name the first one that is not a number
bool env(const char * n, bool d) { const char * e = getenv(n); return e && *e ? atoi(e) != 0 : d; }

// ---- what stays between calls
struct weight { T t; long at, n; std::vector<float> own; };       // own: a table worked out here (rotation speeds)
struct program { g6_graph * g = nullptr; std::vector<int> outs; std::vector<const void *> uses; int runs = 0; bool saved = false; uint64_t last = 0; };   // outs: nodes whose values llama.cpp wants; uses: buffers it was made for
struct buffer { char * base; size_t size; bool ours; bool cleared = false; };   // cleared: llama.cpp does that with caches, never with weights
struct world { std::mutex mu; g6_dev * dev = nullptr; g6_memory * mem = nullptr; std::string shell, p0, cache; std::unordered_map<uint64_t, std::unique_ptr<program>> progs; std::set<buffer *> bufs; std::map<std::pair<const void *, size_t>, uint64_t> hashes; std::map<char *, g6_window> caches; uint64_t clock = 0; };
world & W() { static world * w = new world; return *w; }
bool ready() { static const bool ok = [] { world & w = W(); Dl_info i; std::string here = "."; if (dladdr((void *) &W, &i) && i.dli_fname) { here = i.dli_fname; const size_t c = here.rfind('/'); here = c == std::string::npos ? "." : here.substr(0, c); }
    const char * s = getenv("G6_GRAPH_SHELL"), * p = getenv("G6_GRAPH_P0"), * c = getenv("G6_GRAPH_CACHE"); w.shell = s ? s : here + "/exprot_m16"; w.p0 = p ? p : here + "/p0.bin"; w.cache = c ? c : here + "/cache"; struct stat t; if (stat(w.cache.c_str(), &t)) w.cache.clear(); setenv("G6_GRAPH_BITS", "8", 0);
    if (stat(w.p0.c_str(), &t)) { LOG("%s is missing", w.p0.c_str()); return false; } w.dev = g6_open(6); if (!w.dev) { LOG("the NPU does not open (root?)"); return false; } w.mem = g6_memory_new(w.dev); return true; }(); return ok; }
void forget(const void * b) { world & w = W(); for (auto i = w.progs.begin(); i != w.progs.end();) { bool hit = !b; for (const void * u : i->second->uses) hit |= u == b; if (hit) { g6_graph_close(i->second->g); i = w.progs.erase(i); } else ++i; } }

// ---- buffers: ordinary memory. Of a cache, the part that a chat really uses becomes NPU memory and grows with it (512 words, 1,024, 2,048 ..): a large context costs nothing until somebody fills it
ggml_backend_buffer_type_t buft();
void b_free(ggml_backend_buffer_t b) { buffer * c = (buffer *) b->context; world & w = W(); std::lock_guard<std::mutex> l(w.mu); forget(c); for (auto i = w.hashes.begin(); i != w.hashes.end();) if ((const char *) i->first.first >= c->base && (const char *) i->first.first < c->base + c->size) i = w.hashes.erase(i); else ++i; if (c->ours) g6_memory_remove(w.mem, c->base, c->size); for (auto i = w.caches.begin(); i != w.caches.end();) if (i->first >= c->base && i->first < c->base + c->size) i = w.caches.erase(i); else ++i; if (c->ours) munmap(c->base, c->size); w.bufs.erase(c); delete c; }
void * b_base(ggml_backend_buffer_t b) { return ((buffer *) b->context)->base; }
void wrote(ggml_backend_buffer_t b) { if (((buffer *) b->context)->cleared) g6_memory_written(W().mem); }
void b_memset(ggml_backend_buffer_t b, ggml_tensor * t, uint8_t v, size_t o, size_t n) { memset((char *) t->data + o, v, n); wrote(b); }
void b_set(ggml_backend_buffer_t b, ggml_tensor * t, const void * d, size_t o, size_t n) { memcpy((char *) t->data + o, d, n); wrote(b); }
void b_get(ggml_backend_buffer_t, const ggml_tensor * t, void * d, size_t o, size_t n) { memcpy(d, (const char *) t->data + o, n); }
bool b_cpy(ggml_backend_buffer_t b, const ggml_tensor * s, ggml_tensor * d) { if (!ggml_backend_buffer_is_host(s->buffer)) return false; memcpy(d->data, s->data, ggml_nbytes(s)); wrote(b); return true; }
void b_clear(ggml_backend_buffer_t b, uint8_t v) { buffer * c = (buffer *) b->context; const bool fresh = !c->cleared; c->cleared = true; if (v || !fresh) { world & w = W(); std::lock_guard<std::mutex> l(w.mu); if (v || !c->ours) memset(c->base, v, c->size); else { for (auto & i : w.caches) if (i.first >= c->base && i.first < c->base + c->size) memset(i.first, 0, i.second.bytes); } } wrote(b); }   // new memory is 0 already, and only what was used has to be cleared
ggml_backend_buffer_i biface() { ggml_backend_buffer_i i = {}; i.free_buffer = b_free; i.get_base = b_base; i.memset_tensor = b_memset; i.set_tensor = b_set; i.get_tensor = b_get; i.cpy_tensor = b_cpy; i.clear = b_clear; return i; }
ggml_backend_buffer_t wrap(char * p, size_t n, bool ours) { buffer * c = new buffer{ p, n, ours }; { std::lock_guard<std::mutex> l(W().mu); W().bufs.insert(c); } return ggml_backend_buffer_init(buft(), biface(), c, n); }
const char * t_name(ggml_backend_buffer_type_t) { return "G6GRAPH"; }
ggml_backend_buffer_t t_alloc(ggml_backend_buffer_type_t, size_t n) { const size_t z = (n + 8191) / 4096 * 4096; void * p = mmap(nullptr, z, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); return p == MAP_FAILED ? nullptr : wrap((char *) p, z, true); }
size_t t_align(ggml_backend_buffer_type_t) { return 4096; }       // every cache has pages of its own
bool t_host(ggml_backend_buffer_type_t) { return true; }
buffer * of(T t) { while (t->view_src) t = t->view_src; return t->buffer && t->buffer->iface.free_buffer == b_free ? (buffer *) t->buffer->context : nullptr; }

// ---- translation
enum role { WEIGHT, CACHE, INPUT, VALUE };
T root(T t) { while (t->view_src) t = t->view_src; return t; }
role role_of(T t) { t = root(t); if (t->op != GGML_OP_NONE) return VALUE; if (t->buffer) { const auto u = ggml_backend_buffer_get_usage(t->buffer); if (u != GGML_BACKEND_BUFFER_USAGE_COMPUTE && ((of(t) && of(t)->cleared) || !strncmp(t->name, "cache_", 6))) return CACHE; if (u == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) return WEIGHT; } return INPUT; }
bool is_view(T t);
bool works(T t) { return !is_view(t) && t->op != GGML_OP_NONE && (t->flags & GGML_TENSOR_FLAG_COMPUTE) && ggml_nelements(t) > 0; }   // llama.cpp also plans steps that it leaves out, and steps without values: nobody wants scores for the first parts of a long text
bool is_view(T t) { return t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE; }
int half_of(ggml_type t) { return t == GGML_TYPE_F16 ? 1 : t == GGML_TYPE_BF16 ? 2 : t == GGML_TYPE_F32 ? 0 : -1; }
typedef std::vector<long> dims;
std::string list(const dims & d) { std::string s = "["; for (size_t i = 0; i < d.size(); ++i) s += (i ? "," : "") + std::to_string(d[i]); return s + "]"; }
dims shape(T t) { return { (long) t->ne[3], (long) t->ne[2], (long) t->ne[1], (long) t->ne[0] }; }   // ggml counts from the inside out
float fp(T t, int i) { float f; memcpy(&f, (const int32_t *) t->op_params + i, 4); return f; }
struct translation {
  const ggml_cgraph * cg; std::string js = "["; std::vector<weight> w; std::vector<T> in; long values = 0; int states = 0, tmp = 0; std::unordered_map<T, std::string> name; std::set<const void *> uses; std::unordered_map<T, int> readers; std::string bad; std::map<std::string, std::string> speeds;
  void item(const std::string & s) { if (js.size() > 1) js += ",\n"; js += s; }
  std::string num(double v) { return fmt("%.9g", v); }
  static std::string n(const std::string & s) { return "{\"n\":\"" + s + "\"}"; }
  std::string op(const char * kind, const std::string & args, const dims & d) { const std::string me = "v" + std::to_string(tmp++); item("[\"op\",\"" + me + "\",\"" + kind + "\",[" + args + "],{}," + list(d) + (checking() ? ",0]" : "]")); return me; }
  std::string view(const std::string & a, const dims & d) { return op("view.default", n(a) + "," + list(d), d); }
  std::string fail(const std::string & why) { if (bad.empty()) bad = why; return "?"; }
  long place(T t, long cnt, std::vector<float> own = {}) { const long at = values; w.push_back({ t, at, cnt, std::move(own) }); values += (cnt + 1023) / 1024 * 1024; return at; }
  std::string leaf(T t) {                                        // a weight, a cache or an input: memory without gaps
    auto i = name.find(t); if (i != name.end()) return i->second; const std::string me = (role_of(t) == WEIGHT ? "w" : role_of(t) == CACHE ? "c" : "i") + std::to_string(tmp++); dims d = shape(t); while (d.size() > 1 && d[0] == 1) d.erase(d.begin()); const long cnt = ggml_nelements(t); if (buffer * b = of(t)) uses.insert(b);
    switch (role_of(t)) {
      case WEIGHT: item("[\"param\",\"" + me + "\"," + list(d) + "," + std::to_string(place(t, cnt)) + "]"); break;
      case CACHE: { buffer * b = of(t); const int h = half_of(t->type); if (h < 0) return fail(fmt("a cache of type %s", ggml_type_name(t->type))); if (!b) return fail(fmt("the cache %s does not lie in this backend's memory", t->name)); auto c = W().caches.find((char *) t->data); if (c == W().caches.end()) return fail("a cache without NPU memory"); const long rb = (long) ggml_row_size(t->type, t->ne[0]); d = { std::min((long) ggml_nelements(t) / (long) t->ne[0], (long) c->second.bytes / rb), (long) t->ne[0] }; item("[\"state\",\"" + me + "\"," + std::to_string(states++) + "," + list(d) + "," + std::to_string(c->second.from) + "," + std::to_string(h) + "]"); break; }
      default: item("[\"input\",\"" + me + "\"," + std::to_string(in.size()) + "," + list(shape(t)) + ",-1]"); in.push_back(t); }
    return name[t] = me; }
  std::string val(T t) {                                          // what t is called in the steps; views are written down when somebody needs them
    auto i = name.find(t); if (i != name.end()) return i->second; if (t->op == GGML_OP_NONE && !t->view_src) return leaf(t); const long ts = (long) ggml_type_size(t->type);
    if (t->op == GGML_OP_RESHAPE) return name[t] = view(val(t->src[0]), shape(t));
    if (t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE) { int ax[4] = { 1, 0, 2, 3 }; if (t->op == GGML_OP_PERMUTE) memcpy(ax, t->op_params, sizeof ax); dims p(4), a = shape(t->src[0]); for (int s = 0; s < 4; ++s) p[3 - ax[s]] = 3 - s; const std::string x = view(val(t->src[0]), a); return name[t] = op("permute.default", n(x) + "," + list(p), shape(t)); }
    if (t->view_src) { if (t->type != t->view_src->type || t->view_offs % ts) return fail(fmt("a view with another type (%s)", t->name)); dims st(4); for (int k = 0; k < 4; ++k) { if (t->nb[k] % ts) return fail("a view between two values"); st[3 - k] = (long) t->nb[k] / ts; } T r = root(t); return name[t] = op("strided.default", n(val(r)) + "," + list(st) + "," + std::to_string((long) t->view_offs / ts), shape(t)); }
    return fail(fmt("%s (%s) is read before it is calculated", ggml_op_desc(t), t->name)); }
  std::string two(const char * kind, const std::string & a, const std::string & b, const dims & d) { return op(kind, a + "," + b, d); }
  std::string table(const std::vector<float> & f) { std::string key((const char *) f.data(), f.size() * 4); auto i = speeds.find(key); if (i != speeds.end()) return i->second; const std::string me = "s" + std::to_string(tmp++); item("[\"param\",\"" + me + "\",[" + std::to_string(f.size()) + "]," + std::to_string(place(nullptr, (long) f.size(), f)) + "]"); return speeds[key] = me; }
  std::string rope(T t) { const int nd = ggml_get_op_params_i32(t, 1), mode = ggml_get_op_params_i32(t, 2), notrunc = ggml_get_op_params_i32(t, 3), ctx = ggml_get_op_params_i32(t, 4); const float base = fp(t, 5), fs = fp(t, 6), ext = fp(t, 7), att = fp(t, 8), fast = fp(t, 9), slow = fp(t, 10); const float * ff = t->src[2] ? (const float *) t->src[2]->data : nullptr;   // as in ggml-cpu/ops.cpp
    const auto corr = [&](float rot) { return nd * logf((float) ctx / (rot * 2 * (float) M_PI)) / (2 * logf(base)); }; float lo = 0, hi = 0; if (ext != 0) { lo = corr(fast); hi = corr(slow); if (!notrunc) lo = floorf(lo), hi = ceilf(hi); lo = std::max(0.f, lo); hi = std::min((float) nd - 1, hi); } const float mscale = ext != 0 ? att * (1 + .1f * logf(1 / fs)) : att;
    std::vector<float> f((size_t) nd / 2); for (int i = 0; i < nd / 2; ++i) { const float x = powf(base, -2.f * (float) i / (float) nd) / (ff ? ff[i] : 1); float mix = 0; if (ext != 0) mix = (1 - std::min(1.f, std::max(0.f, ((float) i - lo) / std::max(.001f, hi - lo)))) * ext; f[(size_t) i] = x * (fs * (1 - mix) + mix); }
    return op("turn.default", n(view(val(t->src[0]), shape(t))) + "," + n(val(t->src[1])) + "," + n(table(f)) + "," + (mode == GGML_ROPE_TYPE_NORMAL ? "1" : "0") + "," + num(mscale), shape(t)); }
  std::string silu(const std::string & x, const dims & d) { return two("mul.Tensor", n(x), n(op("sigmoid.default", n(x), d)), d); }
  std::string gelu(const std::string & x, const dims & d) { const std::string q = two("mul.Tensor", n(x), n(x), d), c = two("mul.Tensor", n(two("mul.Tensor", n(q), n(x), d)), "0.044715", d), s = two("mul.Tensor", n(two("add.Tensor", n(x), n(c), d)), "0.79788456", d), h = op("tanh.default", n(s), d); return two("mul.Tensor", n(two("mul.Tensor", n(x), "0.5", d)), n(two("add.Tensor", n(h), "1", d)), d); }
  T only_reader(T t, int i) { if ((t->flags & GGML_TENSOR_FLAG_OUTPUT) || readers[t] != 1) return nullptr; for (int k = i + 1; k < cg->n_nodes && k < i + 4; ++k) for (int s = 0; s < GGML_MAX_SRC; ++s) if (cg->nodes[k]->src[s] == t) return cg->nodes[k]; return nullptr; }
  void node(int i) { ggml_tensor * t = cg->nodes[i]; if (name.count(t) || !works(t)) return; const dims d = shape(t); T a = t->src[0], b = t->src[1]; std::string y; const long D = d[3], rows = d[0] * d[1] * d[2];
    switch (t->op) {
      case GGML_OP_GET_ROWS: { const std::string x = role_of(a) == WEIGHT && !a->view_src ? val(a) : view(val(a), { (long) a->ne[1], (long) a->ne[0] }); y = view(op("take.default", n(x) + "," + n(view(val(b), { rows })), { rows, D }), d); break; }
      case GGML_OP_RMS_NORM: { T m = only_reader(t, i); if (m && m->op == GGML_OP_MUL && m->src[0] == t && role_of(m->src[1]) == WEIGHT && ggml_nelements(m->src[1]) == D && !m->src[1]->view_src) { y = op("rms_norm.default", n(val(a)) + "," + n(val(m->src[1])) + "," + num(fp(t, 0)), d); name[m] = y; } else y = op("rms_norm.default", n(val(a)) + ",null," + num(fp(t, 0)), d); break; }
      case GGML_OP_ADD: y = two("add.Tensor", n(val(a)), n(val(b)), d); break; case GGML_OP_SUB: y = two("sub.Tensor", n(val(a)), n(val(b)), d); break; case GGML_OP_MUL: y = two("mul.Tensor", n(val(a)), n(val(b)), d); break; case GGML_OP_DIV: y = two("div.Tensor", n(val(a)), n(val(b)), d); break;
      case GGML_OP_SCALE: y = two("mul.Tensor", n(val(a)), num(fp(t, 0)), d); if (fp(t, 1) != 0) y = two("add.Tensor", n(y), num(fp(t, 1)), d); break;
      case GGML_OP_SQR: y = two("mul.Tensor", n(val(a)), n(val(a)), d); break; case GGML_OP_SQRT: y = op("sqrt.default", n(val(a)), d); break; case GGML_OP_LOG: y = op("log.default", n(val(a)), d); break; case GGML_OP_SIN: y = op("sin.default", n(val(a)), d); break; case GGML_OP_COS: y = op("cos.default", n(val(a)), d); break;
      case GGML_OP_CLAMP: y = two("minimum.default", n(two("maximum.default", n(val(a)), num(fp(t, 0)), d)), num(fp(t, 1)), d); break;
      case GGML_OP_MUL_MAT: { const long K = a->ne[0], N = a->ne[1]; if (role_of(a) == WEIGHT) { const std::string x = view(val(b), { rows, K }), m = op("permute.default", n(val(a)) + ",[1,0]", { K, N }); y = view(op("mm.default", n(x) + "," + n(m), { rows, N }), d); }
        else { const long B = d[0] * d[1]; const std::string x = view(val(b), { B, d[2], K }), m = view(val(a), { B, N, K }); y = view(op("bmm.default", n(x) + "," + n(op("permute.default", n(m) + ",[0,2,1]", { B, K, N })), { B, d[2], N }), d); } break; }
      case GGML_OP_ROPE: y = rope(t); break;
      case GGML_OP_SET_ROWS: { T c = t->src[2] ? t->src[2] : t->view_src; const bool mem = role_of(c) == CACHE; std::string x; long rows2 = (long) c->ne[1]; if (mem) { T r = root(c); if (c->data != r->data || c->ne[0] != r->ne[0]) { y = fail("rows of a part of a cache"); break; } x = val(r); rows2 = std::min((long) ggml_nelements(r) / (long) r->ne[0], (long) W().caches[(char *) r->data].bytes / (long) ggml_row_size(r->type, r->ne[0])); } else x = view(val(c), { rows2, (long) c->ne[0] });
        y = op("put.default", n(x) + "," + n(view(val(a), { (long) a->ne[1], (long) a->ne[0] })) + "," + n(view(val(b), { (long) a->ne[1] })), { rows2, (long) c->ne[0] }); if (!mem) y = view(y, d); break; }
      case GGML_OP_FLASH_ATTN_EXT: { T v = t->src[2], m = t->src[3]; const long H = a->ne[2], Q = a->ne[1], Z = a->ne[0]; const auto three = [&](T x) { return view(val(x), { (long) x->ne[2], (long) x->ne[1], (long) x->ne[0] }); }; std::string k = "null"; if (m) k = n(view(val(m), { (long) m->ne[1], (long) m->ne[0] }));
        y = op("attention.default", n(three(a)) + "," + n(three(b)) + "," + n(three(v)) + "," + k + "," + num(fp(t, 0)), { H, Q, Z }); y = view(op("permute.default", n(y) + ",[1,0,2]", { Q, H, Z }), d); break; }
      case GGML_OP_SOFT_MAX: { y = val(a); if (fp(t, 0) != 1) y = two("mul.Tensor", n(y), num(fp(t, 0)), d); if (b) y = two("add.Tensor", n(y), n(val(b)), d); y = op("_softmax.default", n(y) + ",3", d); break; }
      case GGML_OP_CONT: case GGML_OP_DUP: y = role_of(a) == CACHE || t->op == GGML_OP_DUP ? op("copy.default", n(view(val(a), d)), d) : view(val(a), d); break;
      case GGML_OP_CPY: y = role_of(b) == CACHE ? op("write.default", n(val(b)) + "," + n(view(val(a), shape(b))), shape(b)) : role_of(a) == CACHE ? op("copy.default", n(view(val(a), d)), d) : view(val(a), d); break;
      case GGML_OP_CONCAT: y = op("cat.default", "[" + n(val(a)) + "," + n(val(b)) + "]," + std::to_string(3 - ggml_get_op_params_i32(t, 0)), d); break;
      case GGML_OP_NORM: { dims o = d; o[3] = 1; const std::string x = val(a), m = op("mean.dim", n(x) + ",[3],true", o), c = two("sub.Tensor", n(x), n(m), d), q = op("mean.dim", n(two("mul.Tensor", n(c), n(c), d)) + ",[3],true", o); y = two("mul.Tensor", n(c), n(op("rsqrt.default", n(two("add.Tensor", n(q), num(fp(t, 0)), o)), o)), d); break; }
      case GGML_OP_UNARY: { const std::string x = val(a); switch (ggml_get_unary_op(t)) { case GGML_UNARY_OP_SILU: y = silu(x, d); break; case GGML_UNARY_OP_GELU: y = gelu(x, d); break; case GGML_UNARY_OP_GELU_QUICK: y = two("mul.Tensor", n(x), n(op("sigmoid.default", n(two("mul.Tensor", n(x), "1.702", d)), d)), d); break; case GGML_UNARY_OP_RELU: y = two("maximum.default", n(x), "0", d); break; case GGML_UNARY_OP_TANH: y = op("tanh.default", n(x), d); break; case GGML_UNARY_OP_SIGMOID: y = op("sigmoid.default", n(x), d); break; case GGML_UNARY_OP_EXP: y = op("exp.default", n(x), d); break; case GGML_UNARY_OP_NEG: y = op("neg.default", n(x), d); break; default: y = fail("?"); } break; }
      case GGML_OP_GLU: { std::string p, q; if (b) p = val(a), q = val(b); else { const int sw = ggml_get_op_params_i32(t, 1); dims st = { (long) (a->nb[3] / 4), (long) (a->nb[2] / 4), (long) (a->nb[1] / 4), 1 }; const std::string x = view(val(a), shape(a)); p = op("slice.Tensor", n(x) + ",3," + std::to_string(sw ? D : 0) + "," + std::to_string(sw ? 2 * D : D) + ",1", d); q = op("slice.Tensor", n(x) + ",3," + std::to_string(sw ? 0 : D) + "," + std::to_string(sw ? D : 2 * D) + ",1", d); }
        switch (ggml_get_glu_op(t)) { case GGML_GLU_OP_SWIGLU: y = op("swiglu.default", n(p) + "," + n(q), d); break; case GGML_GLU_OP_GEGLU: y = two("mul.Tensor", n(gelu(p, d)), n(q), d); break; case GGML_GLU_OP_REGLU: y = two("mul.Tensor", n(two("maximum.default", n(p), "0", d)), n(q), d); break; default: y = fail("?"); } break; }
      default: y = fail(fmt("%s (%s) is not built", ggml_op_desc(t), t->name)); }
    name[t] = y; }
};
bool fits(T a, T b) { for (int i = 0; i < 4; ++i) if (b->ne[i] != a->ne[i] && b->ne[i] != 1) return false; return true; }
bool given(T t) { return role_of(t) == WEIGHT || (t->op == GGML_OP_NONE && !t->view_src && half_of(t->type) < 0 && ggml_get_type_traits(t->type)->to_float); }   // a weight. While it loads a model llama.cpp asks with weights that have no memory yet
// Can the translation above do it? Asked while llama.cpp plans, so a stop comes at the start and not in the middle of a chat
const char * why_not(T t) { T a = t->src[0], b = t->src[1]; const auto f32 = [](T x) { return !x || x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16 || x->type == GGML_TYPE_BF16; };
  switch (t->op) {
    case GGML_OP_NONE: case GGML_OP_RESHAPE: case GGML_OP_VIEW: case GGML_OP_PERMUTE: case GGML_OP_TRANSPOSE: return nullptr;
    case GGML_OP_GET_ROWS: if (a->ne[2] != 1 || a->ne[3] != 1 || b->ne[1] != 1) return "rows of more than one table"; return f32(a) || given(a) ? nullptr : "type of the table";
    case GGML_OP_ADD: case GGML_OP_SUB: case GGML_OP_MUL: case GGML_OP_DIV: return !f32(a) || !f32(b) || t->type != GGML_TYPE_F32 ? "types" : fits(a, b) ? nullptr : "a pattern that is repeated";
    case GGML_OP_RMS_NORM: case GGML_OP_NORM: case GGML_OP_SCALE: case GGML_OP_SQR: case GGML_OP_SQRT: case GGML_OP_LOG: case GGML_OP_SIN: case GGML_OP_COS: case GGML_OP_CLAMP: return f32(a) && t->type == GGML_TYPE_F32 ? nullptr : "types";
    case GGML_OP_MUL_MAT: if (b->type != GGML_TYPE_F32 && !(f32(b))) return "types"; if (given(a)) return a->view_src || a->ne[2] != 1 || a->ne[3] != 1 ? "weights with more than two dimensions" : a->type == GGML_TYPE_F32 || ggml_get_type_traits(a->type)->to_float ? nullptr : "type of the weights"; return !f32(a) ? "types" : a->ne[2] == b->ne[2] && a->ne[3] == b->ne[3] ? nullptr : "batches of different size";
    case GGML_OP_ROPE: { const int mode = ggml_get_op_params_i32(t, 2), nd = ggml_get_op_params_i32(t, 1); if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX) return "this kind of position"; if (nd != a->ne[0] || ggml_get_op_params_i32(t, 15)) return "only a part of the values is rotated"; if (a->ne[3] != 1 || !f32(a)) return "dimensions"; if (t->src[2] && role_of(t->src[2]) != WEIGHT) return "factors that are calculated"; return nullptr; }
    case GGML_OP_SET_ROWS: { T c = t->src[2] ? t->src[2] : t->view_src; return !c || half_of(c->type) < 0 ? "type of the cache" : a->ne[2] != 1 || a->ne[3] != 1 || c->ne[2] != 1 || c->ne[3] != 1 || b->ne[1] != 1 ? "dimensions" : nullptr; }
    case GGML_OP_FLASH_ATTN_EXT: { T v = t->src[2], m = t->src[3]; if (fp(t, 1) != 0 || fp(t, 2) != 0 || t->src[4] || t->src[5]) return "ALiBi, soft limits or sinks"; if (a->ne[3] != 1 || b->ne[3] != 1) return "several streams (use one unified cache)"; if (v->ne[0] != b->ne[0]) return "keys and values of different size"; if (half_of(b->type) < 0 || b->type != v->type) return "type of the cache"; return m && (m->ne[2] != 1 || m->ne[3] != 1) ? "a mask per head" : nullptr; }
    case GGML_OP_SOFT_MAX: return fp(t, 1) != 0 || t->src[2] ? "ALiBi or sinks" : f32(a) && f32(b) && (!b || fits(a, b)) ? nullptr : "types or shapes";
    case GGML_OP_CONT: case GGML_OP_DUP: case GGML_OP_CPY: return f32(a) && half_of(t->type) >= 0 && (t->type == GGML_TYPE_F32 || t->op == GGML_OP_CPY) ? nullptr : "types";
    case GGML_OP_CONCAT: return a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_F32 ? nullptr : "types";
    case GGML_OP_UNARY: switch (ggml_get_unary_op(t)) { case GGML_UNARY_OP_SILU: case GGML_UNARY_OP_GELU: case GGML_UNARY_OP_GELU_QUICK: case GGML_UNARY_OP_RELU: case GGML_UNARY_OP_TANH: case GGML_UNARY_OP_SIGMOID: case GGML_UNARY_OP_EXP: case GGML_UNARY_OP_NEG: return f32(a) ? nullptr : "types"; default: return "this function"; }
    case GGML_OP_GLU: switch (ggml_get_glu_op(t)) { case GGML_GLU_OP_SWIGLU: case GGML_GLU_OP_GEGLU: case GGML_GLU_OP_REGLU: return f32(a) && f32(b) ? nullptr : "types"; default: return "this function"; }
    default: return "not built yet"; } }

// ---- running
struct maker { translation * t; };
int fetch(void * u, long at, long cnt, float * to) { for (const weight & w : ((maker *) u)->t->w) if (w.at == at && w.n == cnt) { if (!w.t) { memcpy(to, w.own.data(), (size_t) cnt * 4); return 0; } if (w.t->type == GGML_TYPE_F32) { memcpy(to, w.t->data, (size_t) cnt * 4); return 0; } const auto f = ggml_get_type_traits(w.t->type)->to_float; const long row = w.t->ne[0]; const size_t rb = ggml_row_size(w.t->type, row); for (long r = 0; r < cnt / row; ++r) f((const char *) w.t->data + (size_t) r * rb, to + r * row, row); return 0; } return 1; }
int grid(void * u, long at) { for (const weight & w : ((maker *) u)->t->w) if (w.at == at && w.t) return half_of(w.t->type) >= 0 ? -1 : 0; return -1; }
// Weights that go to the NPU as they are in the file: whole numbers and one scale per block. Each block = fp16 scale + 16 bytes. Q2_0 has -1..2, the NPU's 2 bits are -2..1: both signs turned round
int blocks(void * u, long at, int * bits) { for (const weight & w : ((maker *) u)->t->w) if (w.at == at && w.t) switch (w.t->type) { case GGML_TYPE_Q1_0: *bits = 2; return 128; case GGML_TYPE_Q2_0: *bits = 2; return 64; case GGML_TYPE_Q4_0: *bits = 4; return 32; default: return 0; } return 0; }
void block_row(void * u, long at, long row, int8_t * q, uint16_t * s) { for (const weight & w : ((maker *) u)->t->w) if (w.at == at && w.t) { const long K = w.t->ne[0]; const uint8_t * p = (const uint8_t *) w.t->data + (size_t) row * ggml_row_size(w.t->type, K);
    if (w.t->type == GGML_TYPE_Q1_0) for (long b = 0; b < K / 128; ++b, p += 18) { memcpy(s + b, p, 2); for (int j = 0; j < 128; ++j) *q++ = (int8_t) ((p[2 + j / 8] >> j % 8 & 1) * 2 - 1); }
    else if (w.t->type == GGML_TYPE_Q2_0) for (long b = 0; b < K / 64; ++b, p += 18) { memcpy(s + b, p, 2); s[b] ^= 0x8000; for (int j = 0; j < 64; ++j) *q++ = (int8_t) (1 - (p[2 + j / 4] >> j % 4 * 2 & 3)); }
    else for (long b = 0; b < K / 32; ++b, p += 18) { memcpy(s + b, p, 2); for (int j = 0; j < 16; ++j) q[j] = (int8_t) ((p[2 + j] & 15) - 8), q[16 + j] = (int8_t) ((p[2 + j] >> 4) - 8); q += 32; } return; } }
uint64_t hash(void * u, long at, long cnt) { world & g = W(); for (const weight & w : ((maker *) u)->t->w) if (w.at == at && w.n == cnt) { if (!w.t) return g6_graph_hash(w.own.data(), (size_t) cnt * 4); const size_t n = ggml_nbytes(w.t); const bool known = of(w.t); const auto k = std::make_pair((const void *) w.t->data, n); if (known) { auto i = g.hashes.find(k); if (i != g.hashes.end()) return i->second; } const uint64_t h = g6_graph_hash(w.t->data, n) * 31 + (uint64_t) w.t->type; if (known) g.hashes[k] = h; return h; } return 0; }
struct mixer { uint64_t h = 0x9E3779B97F4A7C15ull; void add(uint64_t v) { h = (h ^ v) * 0xD6E8FEB86659FD93ull; h ^= h >> 32; } void mem(const void * p, size_t n) { const char * c = (const char *) p; for (; n >= 8; c += 8, n -= 8) { uint64_t v; memcpy(&v, c, 8); add(v); } } };
// The same graph again? Operations, shapes and who reads what count; of weights and caches also where they are. Collects the inputs in the order of their first use, as the translation does
uint64_t sign(const ggml_cgraph * cg, std::vector<T> & in) { mixer m; std::unordered_map<T, uint64_t> id; id.reserve((size_t) cg->n_nodes * 2); const auto one = [&](T t) { m.add((uint64_t) t->op << 32 | (uint64_t) t->type << 8 | (uint64_t) (t->flags & GGML_TENSOR_FLAG_OUTPUT)); m.mem(t->ne, sizeof t->ne); m.mem(t->nb, sizeof t->nb); m.add(t->view_offs); };
  std::vector<T> todo; for (int i = 0; i < cg->n_nodes; ++i) { T t = cg->nodes[i]; if (!(t->flags & GGML_TENSOR_FLAG_COMPUTE)) continue; for (int s = -1; s < GGML_MAX_SRC; ++s) { T x = s < 0 ? t->view_src : t->src[s]; if (!x) { m.add(7); continue; } auto f = id.find(x); if (f == id.end()) { one(x); if (x->op == GGML_OP_NONE && !x->view_src) { const role r = role_of(x); if (r == INPUT) { if (ggml_nelements(x) > 0) in.push_back(x); } else m.add((uint64_t) (uintptr_t) x->data); } f = id.emplace(x, id.size()).first; } m.add(f->second); } one(t); m.mem(t->op_params, sizeof t->op_params); id.emplace(t, id.size()); } return m.h; }
void number(float * to, T t) { const long n = ggml_nelements(t); const char * p = (const char *) t->data; switch (t->type) { case GGML_TYPE_F32: memcpy(to, p, (size_t) n * 4); break; case GGML_TYPE_I32: for (long i = 0; i < n; ++i) to[i] = (float) ((const int32_t *) p)[i]; break; case GGML_TYPE_I64: for (long i = 0; i < n; ++i) to[i] = (float) ((const int64_t *) p)[i]; break; case GGML_TYPE_F16: ggml_fp16_to_fp32_row((const ggml_fp16_t *) p, to, n); break; case GGML_TYPE_BF16: ggml_bf16_to_fp32_row((const ggml_bf16_t *) p, to, n); break; default: GGML_ABORT("g6graph: input %s has type %s", t->name, ggml_type_name(t->type)); } }
// How far into a cache a graph looks, rounded up to 512 rows, 1,024, 2,048 .. Writing rows by number (v = NULL) does not count: llama.cpp writes only where it also looks
void reach(T x, T v, std::map<char *, size_t> & want) { T r = root(x); const size_t rb = ggml_row_size(r->type, r->ne[0]), all = (size_t) (ggml_nelements(r) / r->ne[0]); size_t rows = 1; if (v && v != r) { size_t e = v->view_offs; for (int k = 0; k < 4; ++k) e += (size_t) (v->ne[k] - 1) * v->nb[k]; rows = e / rb + 1; } else if (v && !strncmp(r->name, "cache_", 6) && v->op == GGML_OP_NONE) rows = 1; size_t z = 512; while (z < rows) z *= 2; if (z > all) z = all; size_t & q = want[(char *) r->data]; if (z * rb > q) q = z * rb; }
program * make(const ggml_cgraph * cg, uint64_t key, const std::vector<T> & in) { world & w = W(); const double t0 = g6_now_ms(); translation t; t.cg = cg; std::map<char *, size_t> want;
  for (int i = 0; i < cg->n_nodes; ++i) if (cg->nodes[i]->flags & GGML_TENSOR_FLAG_COMPUTE) for (int s = -1; s < GGML_MAX_SRC; ++s) { T x = s < 0 ? cg->nodes[i]->view_src : cg->nodes[i]->src[s]; if (!x) continue; if (s >= 0) ++t.readers[x]; if (role_of(x) == CACHE && of(x)) reach(x, s == 2 && cg->nodes[i]->op == GGML_OP_SET_ROWS ? nullptr : x, want); }
  if (!want.empty()) { bool more = false; for (auto & i : want) { auto c = w.caches.find(i.first); if (c == w.caches.end() || c->second.bytes < i.second) { more = true; w.caches[i.first] = { i.first, i.second, 0 }; } } if (more) { forget(nullptr); std::vector<g6_window> v; size_t sum = 0; for (auto & i : w.caches) v.push_back(i.second), sum += i.second.bytes; if (g6_memory_lay(w.mem, v.data(), (int) v.size())) { LOG("%s", g6_graph_error()); w.caches.clear(); return nullptr; } for (const g6_window & q : v) w.caches[(char *) q.at] = q; LOG("%zu MB of the caches are in use and lie in NPU memory", sum >> 20); } }
  for (T x : in) t.leaf(x); auto p = std::make_unique<program>(); for (int i = 0; i < cg->n_nodes && t.bad.empty(); ++i) t.node(i);
  std::string out; for (int i = 0; i < cg->n_nodes && t.bad.empty(); ++i) { T x = cg->nodes[i]; if (x->op == GGML_OP_NONE || !(x->flags & GGML_TENSOR_FLAG_COMPUTE) || ggml_nelements(x) <= 0 || role_of(x) == CACHE || (x->op == GGML_OP_CPY && role_of(x->src[1]) == CACHE)) continue; const int all = ggml_node_get_use_count(cg, i); if (!(x->flags & GGML_TENSOR_FLAG_OUTPUT) && all && t.readers[x] >= all) continue; if (is_view(x) && role_of(x) != VALUE) continue; if (!t.name.count(x) && !is_view(x)) continue; out += (out.empty() ? "" : ",") + translation::n(t.val(x)); p->outs.push_back(i); }
  if (t.bad.empty() && out.empty()) { const std::string z = t.op("copy.default", translation::n(t.table({ 0.f })), { 1 }); out = translation::n(z); } t.item("[\"out\",[" + out + "]]"); t.js += "]"; if (env("G6NPU_DUMP")) { FILE * f = fopen("g6graph.json", "w"); if (f) { fputs(t.js.c_str(), f); fclose(f); } }
  if (!t.bad.empty()) { LOG("%s", t.bad.c_str()); return nullptr; } maker mk{ &t }; g6_graph_weights from = {}; from.values = t.values ? t.values : 1024; from.folder = w.cache.c_str(); from.hash = hash; from.user = &mk; from.fetch = fetch; from.grid = grid; from.blocks = blocks; from.block_row = block_row; from.steps = t.js.c_str(); from.steps_length = t.js.size(); from.memory = w.mem;
  const double t1 = g6_now_ms(); p->g = g6_graph_open_from(w.dev, w.shell.c_str(), w.p0.c_str(), "", checking() ? 2 : 0, &from); if (!p->g) { LOG("%s", g6_graph_error()); return nullptr; } int st, np, ti, co; size_t ob; g6_graph_info(p->g, &st, &np, &ti, &co, &ob); const int had = g6_graph_from_file(p->g); p->saved = had != 0 || !ti; for (const void * u : t.uses) p->uses.push_back(u);
  LOG("graph of %d nodes: %d steps on the NPU, %d copies, %s (%.0f MB), %.0f + %.0f ms", cg->n_nodes, np, co, had == 2 ? "weights shared" : had ? "packed weights from disk" : "weights packed", (double) g6_graph_packed_bytes(p->g) / 1e6, t1 - t0, g6_now_ms() - t1);
  if (w.progs.size() >= 32) { auto old = w.progs.begin(); for (auto i = w.progs.begin(); i != w.progs.end(); ++i) if (i->second->last < old->second->last) old = i; g6_graph_close(old->second->g); w.progs.erase(old); } return (w.progs[key] = std::move(p)).get(); }
ggml_status compute(ggml_backend_t, ggml_cgraph * cg) { world & w = W(); std::lock_guard<std::mutex> l(w.mu); static const int show = getenv("G6NPU_TIMES") ? atoi(getenv("G6NPU_TIMES")) : 0; const double t0 = g6_now_ms(); bool any = false; for (int i = 0; i < cg->n_nodes; ++i) any |= works(cg->nodes[i]); if (!any) return GGML_STATUS_SUCCESS; std::vector<T> in; const uint64_t key = sign(cg, in); auto f = w.progs.find(key); program * p = f != w.progs.end() ? f->second.get() : make(cg, key, in); if (!p) return GGML_STATUS_FAILED; p->last = ++w.clock; const double t1 = g6_now_ms();
  size_t n; for (size_t i = 0; i < in.size(); ++i) number(g6_graph_input(p->g, (int) i, &n), in[i]); const double t2 = g6_now_ms(); if (g6_graph_run(p->g)) { LOG("%s", g6_graph_error()); return GGML_STATUS_FAILED; } const double t3 = g6_now_ms();
  if (checking()) { std::vector<float> v(64 << 20); const char * nm, * kd; long c; int bad = 0; for (int i = 0; (c = g6_graph_value(p->g, i, &nm, &kd, v.data(), (long) v.size())) >= 0 && bad < 3; ++i) { long x = 0, first = -1; float top = 0; for (long k = 0; k < c; ++k) { if (v[(size_t) k] == -INFINITY) continue; if (!std::isfinite(v[(size_t) k])) { ++x; if (first < 0) first = k; } else top = std::max(top, fabsf(v[(size_t) k])); } if (x || top > 1e6f) { ++bad; LOG("check: value %s (%s): %ld of %ld are not numbers, the first is number %ld; largest %g", nm, kd, x, c, first, (double) top); } } if (!bad) LOG("check: all values are numbers"); }
  for (size_t i = 0; i < p->outs.size(); ++i) { ggml_tensor * t = cg->nodes[p->outs[i]]; const float * y = g6_graph_result(p->g, (int) i, &n); if (t->type == GGML_TYPE_F32) memcpy(t->data, y, n * 4); else if (t->type == GGML_TYPE_F16) ggml_fp32_to_fp16_row(y, (ggml_fp16_t *) t->data, (int64_t) n); else GGML_ABORT("g6graph: result %s has type %s", t->name, ggml_type_name(t->type)); }
  if (!p->saved && ++p->runs == 1) { p->saved = true; const char * e = getenv("G6_GRAPH_CACHE_MB"); g6_graph_save(p->g, (e && atoll(e) > 0 ? strtoull(e, nullptr, 10) : 4096) << 20); }
  static int told; if (told < show) { ++told; fprintf(stderr, "g6graph: %.2f ms looking, %.2f inputs, %.2f NPU, %.2f results; million cycles:", t1 - t0, t2 - t1, t3 - t2, g6_now_ms() - t3); for (int k = 0; k < 64; ++k) { int c, b; const double y = g6_graph_cycles(p->g, k, &c, &b); if (c) fprintf(stderr, " %d: %.2f/%d", k, y / 1e6, c); } fputc('\n', stderr); } return GGML_STATUS_SUCCESS; }

// ---- what llama.cpp sees
const char * d_name(ggml_backend_dev_t) { return "G6GRAPH"; }
const char * d_desc(ggml_backend_dev_t) { return "Google Tensor G6 NPU, whole graphs"; }
void d_mem(ggml_backend_dev_t, size_t * f, size_t * t) { long a = 0, b = 0, v; char l[128]; FILE * q = fopen("/proc/meminfo", "r"); while (q && fgets(l, sizeof l, q)) { if (sscanf(l, "MemAvailable: %ld", &v) == 1) a = v; if (sscanf(l, "MemTotal: %ld", &v) == 1) b = v; } if (q) fclose(q); *f = (size_t) a << 10; *t = (size_t) b << 10; }
enum ggml_backend_dev_type d_type(ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_GPU; }
void d_props(ggml_backend_dev_t d, ggml_backend_dev_props * p) { memset(p, 0, sizeof *p); p->name = d_name(d); p->description = d_desc(d); p->type = d_type(d); d_mem(d, &p->memory_free, &p->memory_total); p->caps.buffer_from_host_ptr = true; p->caps.mmap_support = true; }
ggml_backend_buffer_type_t d_buft(ggml_backend_dev_t) { return buft(); }
ggml_backend_buffer_t d_from(ggml_backend_dev_t, void * p, size_t n, size_t) { return wrap((char *) p, n, false); }
bool d_op(ggml_backend_dev_t, const ggml_tensor * t) { const char * why = why_not(t); if (!why) return true; if (!(t->flags & GGML_TENSOR_FLAG_COMPUTE) || (t->op == GGML_OP_FLASH_ATTN_EXT && t->src[5])) return false;   /* the second: attention with a list of rows, llama.cpp only asks and then takes the form without */ static std::set<std::string> told; static std::mutex mu; std::lock_guard<std::mutex> l(mu); const bool cpu = env("G6NPU_ALLOW_CPU"); if (told.insert(std::string(ggml_op_desc(t)) + why).second && !env("G6NPU_QUIET")) LOG("%s (%s): %s%s", ggml_op_desc(t), t->name, why, cpu ? ", the CPU does it" : ""); if (!cpu) GGML_ABORT("g6graph: %s is not built for the NPU: %s. G6NPU_ALLOW_CPU=1 lets the CPU do it", ggml_op_desc(t), why); return false; }
bool d_sb(ggml_backend_dev_t, ggml_backend_buffer_type_t b) { return ggml_backend_buft_is_host(b); }
const char * be_name(ggml_backend_t) { return "G6GRAPH"; }
void be_free(ggml_backend_t b) { delete b; }
ggml_backend_t d_init(ggml_backend_dev_t d, const char *) { if (!ready()) return nullptr; static ggml_guid id = { 0x67, 0x36, 0x67, 0x72, 0x61, 0x70, 0x68, 1, 2, 3, 4, 5, 6, 7, 8, 9 }; ggml_backend_i i = {}; i.get_name = be_name; i.free = be_free; i.graph_compute = compute; return new ggml_backend{ &id, i, d, nullptr }; }
const char * r_name(ggml_backend_reg_t) { return "G6GRAPH"; }
size_t r_count(ggml_backend_reg_t) { return ready() ? 1 : 0; }
ggml_backend_dev_t r_dev(ggml_backend_reg_t r, size_t) { static ggml_backend_device d = [r] { ggml_backend_device_i i = {}; i.get_name = d_name; i.get_description = d_desc; i.get_memory = d_mem; i.get_type = d_type; i.get_props = d_props; i.init_backend = d_init; i.get_buffer_type = d_buft; i.buffer_from_host_ptr = d_from; i.supports_op = d_op; i.supports_buft = d_sb; return ggml_backend_device{ i, r, nullptr }; }(); return &d; }
void * r_proc(ggml_backend_reg_t, const char *) { return nullptr; }
}  // namespace
extern "C" { GGML_BACKEND_API ggml_backend_reg_t ggml_backend_g6graph_reg(void); GGML_BACKEND_API ggml_backend_reg_t ggml_backend_init(void); }
ggml_backend_reg_t ggml_backend_g6graph_reg(void) { static ggml_backend_reg r = { GGML_BACKEND_API_VERSION, { r_name, r_count, r_dev, r_proc }, nullptr }; return &r; }
namespace { ggml_backend_buffer_type_t buft() { static ggml_backend_buffer_type t = [] { ggml_backend_buffer_type_i i = {}; i.get_name = t_name; i.alloc_buffer = t_alloc; i.get_alignment = t_align; i.is_host = t_host; return ggml_backend_buffer_type{ i, r_dev(ggml_backend_g6graph_reg(), 0), nullptr }; }(); return &t; } }
ggml_backend_reg_t ggml_backend_init(void) { return ggml_backend_g6graph_reg(); }
