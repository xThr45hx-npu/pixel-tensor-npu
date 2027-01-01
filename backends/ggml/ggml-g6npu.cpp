// ggml-g6npu — Tensor G6 NPU backend for ggml / llama.cpp on libnpu_g6 (Tensor_G6_runtime).
//
// An ACCEL device (like BLAS): weights stay in llama.cpp's CPU buffers; on first use each weight is quantized and
// packed into the NPU layout of a precompiled template program (kernels/manifest.txt) and kept in a dma-buf.
//   MUL_MAT      weight [K,N] x activations → int8 per-channel weights (from any type with to_float; BF16 = the
//                measured recipe), int8 hi/lo activations with a per-token scale (two int8 rows through one weight
//                copy ≈ int16 accuracy), float output. Buckets: 16 rows (decode, ≤8 tokens) and 128 rows (64 tokens).
//   MoE FFN      MUL_MAT_ID(gate) + MUL_MAT_ID(up) + GLU(swiglu) + MUL_MAT_ID(down) run as ONE fused expert program
//                per (expert, ≤16 tokens), for rotated per-channel Q4_0 experts (Gnarl's rot+GPTQ export): the backend
//                applies x' = R1 x on the CPU, the program carries blockdiag(H256)/16 before down. Enabled by
//                G6NPU_EXPERTS=rot (a stock GGUF's experts would be wrong under the rotated program).
//                With the looped program (manifest "exloop", G6NPU_EXLOOP=0 disables): all experts of a layer live in ONE
//                buffer (expert e at e × p1 bytes) and a loop in the program's DIVE image runs n passes per call, reading
//                idx[k], n and the input/output strides from the input: a decode token runs its n_used experts in ONE
//                NPU call; batches run up to G6NPU_LOOP_N (8, max 16) (expert, ≤16 tokens) chunks per call.
//   MUL_MAT tiles   any other [N, K] weight (manifest "tile <rows> <dir>", G6NPU_TILES=0 disables): zero-padded to multiples of
//                1024 and run as a Q x P grid of 1024x1024 int8 tiles in ONE call of a looped template (kernels/tile1024_loop/
//                tile_cave.s: control block Q, P, strides at input+0); each 1024-wide input slice gets its own hi/lo scale and
//                the CPU sums the P partials. 0-30 % more NPU time than a shape-specific template, no compiler per model.
//   MUL_MAT int4   with manifest "tile4 <tokens> <dir> <map.g6i4>" (preferred over int8 tiles; G6NPU_TILE_BITS=8 = int8): 1024xTK
//                int4 tiles (TK = 1024/2048/3072 per map, chosen per weight), each row slice Hadamard-rotated (fixed signs) + per-row int4 scale (MSE clip); the program is
//                y = FC(x, w) + acc and the tile loop (kernels/tile4_loop/tile4_cave.s) accumulates the K slices on the NPU.
//   FLASH_ATTN_EXT  G6NPU_ATTN=1: attention over an int8 mirror of the KV cache on the NPU (ggml-g6npu-attn.inc).
// Everything else (norms, conv1d, router, KV cache, short-context attention) stays on llama.cpp's CPU backend.
// Also: G6NPU_T4_XMAX (int4 tiles: rows above it are pre-scaled by a power of two against fp16 overflow, 1024; rows still non-finite
// are re-run with more headroom), G6NPU_T8_MATCH=<regex> (those weights use int8 tiles even with int4 tiles available),
// G6NPU_ONESHOT=1 (free each packed weight after its single use: a one-pass encoder holds ~one layer on the NPU),
// G6NPU_PACK_CACHE_MIN_FREE_MB (free-disk margin for pack-cache writes, 4096; int4 = <key>.g6t4, int8 tiles = <key>.g6t8).
// G6NPU_STRICT=1 (default off): stop at the first calculation that llama.cpp would do on the CPU, whatever it is; without it every kind is named once (see on_cpu).
// G6NPU_ALLOW_CPU=1 (default off): where the NPU cannot do a layer, go on on the CPU with a warning instead of stopping (see no_npu).
// Env: G6NPU_KERNELS (template dir), G6NPU_EXPERTS=rot, G6NPU_DISABLE=1, G6NPU_VERBOSE=1, G6NPU_UCLAMP_MIN (850; 0 = off), G6NPU_MAX_SLICES (4), G6NPU_IDLE_MS (wake-lock
// release after idle, default 500). Needs root (NPU device) and LD_LIBRARY_PATH=/system/lib64:/vendor/lib64 first.
#include "ggml-g6npu.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include "npu_g6.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <regex>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <fcntl.h>
#include <sched.h>
#include <sys/syscall.h>
#include <arm_neon.h>
#include <unistd.h>

namespace {

double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
bool verbose() { static int v = getenv("G6NPU_VERBOSE") ? 1 : 0; return v; }
// The NPU does the work. Where it cannot, stop and say why: a run that slips onto the CPU looks healthy, and is slow and hot.
// Not meant by this: the glue between programs (norms, RoPE, KV cache, small matrices), and attention below G6NPU_ATTN_MIN cached tokens when someone sets that.
bool allow_cpu() { static const bool a = getenv("G6NPU_ALLOW_CPU") && atoi(getenv("G6NPU_ALLOW_CPU")) != 0; return a; }
__attribute__((format(printf, 1, 2))) void no_npu(const char * fmt, ...) {   // returns only with G6NPU_ALLOW_CPU=1
    char why[1200]; va_list ap; va_start(ap, fmt); vsnprintf(why, sizeof why, fmt, ap); va_end(ap);
    static std::mutex mu; std::lock_guard<std::mutex> lk(mu);
    if (allow_cpu()) {
        static std::set<std::string> said; if (said.insert(why).second) GGML_LOG_WARN("g6npu: on the CPU: %s\n", why);
        return;
    }
    fflush(stdout);
    fprintf(stderr, "\ng6npu: STOPPED, this would run on the CPU: %s\n"
                    "g6npu: G6NPU_ALLOW_CPU=1 allows the CPU where the NPU cannot do it, G6NPU_DISABLE=1 leaves the NPU out.\n", why);
    fflush(stderr); _exit(1);                                  // no abort(): its backtrace would bury the message
}
// Every other calculation that no NPU program takes: norms and activations outside a chain, RoPE, ... llama.cpp puts those on the CPU by itself, without a word. So say which ones, each kind once, or stop (G6NPU_STRICT=1).
// Steps that only move data are glue and not meant. What is not in that list counts as a calculation, so a step that is new in llama.cpp shows up too. Steps without a name are llama.cpp's questions while loading, not part of a graph.
bool strict() { static const bool a = getenv("G6NPU_STRICT") && atoi(getenv("G6NPU_STRICT")) != 0; return a; }
bool moves_data(const ggml_tensor * op) {
    switch (op->op) {
        case GGML_OP_NONE: case GGML_OP_DUP: case GGML_OP_CPY: case GGML_OP_CONT: case GGML_OP_RESHAPE: case GGML_OP_VIEW: case GGML_OP_PERMUTE: case GGML_OP_TRANSPOSE:
        case GGML_OP_GET_ROWS: case GGML_OP_SET_ROWS: case GGML_OP_CONCAT: case GGML_OP_REPEAT: case GGML_OP_SET: case GGML_OP_PAD: case GGML_OP_ROLL: return true;
        default: return false;
    }
}
void on_cpu(const ggml_tensor * op) {
    if (!op->name[0] || moves_data(op)) return;
    if (strict()) { no_npu("%s (%s, %lld x %lld): no NPU program for this step", ggml_op_desc(op), op->name, (long long) op->ne[0], (long long) ggml_nrows(op)); return; }
    static std::mutex mu; static std::set<std::string> said; std::lock_guard<std::mutex> lk(mu); const std::string kind = std::string(ggml_op_desc(op)) + (ggml_nrows(op) == 1 ? ", one row" : "");
    if (said.insert(kind).second) GGML_LOG_WARN("g6npu: calculated on the CPU: %s (first: %s). G6NPU_STRICT=1 stops instead\n", kind.c_str(), op->name);
}
#define G6LOG(...) do { if (verbose()) { fprintf(stderr, "[g6npu] " __VA_ARGS__); } } while (0)

struct tpl_fc { int N, K, rows, chunk; std::string dir; g6_prog * prog = nullptr; };
struct tpl_tile { int rows; std::string dir; g6_prog * prog = nullptr; };   // looped 1024x1024 tile template
struct tpl_tile4 { int M; std::string dir, map; g6_prog * prog = nullptr; g6_i4map * i4 = nullptr; int tk = 0; uint64_t mh = 0; bool cmd = false; };   // looped int4 1024 x tk FMA tile (M tokens); mh = map file hash
struct tpl_ex { int M; std::string map, dir, loop_dir; g6_prog * prog = nullptr, * loop = nullptr; g6_rotmap * rmap = nullptr; };

struct fc_graph { int rows; void * g; g6_buf * in; g6_buf * out; };
struct packed_fc {                       // one weight tensor (sliced along N when N = slices × template N)
    int N, K, slices, nt;               // nt = template N
    bool tiled = false; int Q = 0, P = 0, bits = 8, tk = 1024; size_t tws = 0;   // tiled: Q x P 1024 x tk tiles, all in p1[0] (tile t at t * tws)
    std::vector<g6_buf *> p1;           // per slice
    std::vector<std::vector<fc_graph>> graphs;   // [slice][bucket]
    size_t base = 0; bool cmd = false;  // cmd: a view into a chain's merged buffer (command-list programs); tile 0 at p1[0] + base
};
struct packed_moe { std::vector<g6_buf *> p1; g6_buf * all = nullptr; };   // per expert, or all experts in one buffer (loop)
// looped expert program (kernels/exprot_m16_loop/loop_cave.s): control block at input + LOOP_CTL = int32 idx[16], n, xs, os;
// pass k: weights = p1 + idx[k] × 0x553000, x = input + k × xs (16 rows f32), out = output + k × os (16 rows).
// Decode (one token): xs = 0, os = 8 KB (each pass's row 0 survives the next pass's overlapping write). Batch: one 16-row
// block per chunk, xs = LOOP_XS (128 KB + control page), os = 128 KB.
constexpr size_t LOOP_CTL = 0x20000, LOOP_XS = 0x21000, LOOP_OS = 0x20000, LOOP_ROW = 0x2000;
constexpr int LOOP_MAXN = 16;
void loop_ctl(void * in, const int32_t * idx, int n, uint32_t xs, uint32_t os) {
    char * c = (char *) in + LOOP_CTL; memcpy(c, idx, n * sizeof(int32_t));
    *(int32_t *) (c + 0x40) = n; *(uint32_t *) (c + 0x44) = xs; *(uint32_t *) (c + 0x48) = os;
}

struct inflight { void * req; int slot; };

struct state {
    std::mutex mu;
    bool ok = false, experts = false;
    g6_dev * dev = nullptr;
    std::vector<tpl_fc> fcs;
    std::vector<tpl_tile> tiles; g6_buf * tin = nullptr, * tout = nullptr;   // tile programs; shared scratch (grown on demand)
    std::vector<tpl_tile4> tiles4; g6_buf * t4in0 = nullptr, * t4in1 = nullptr, * t4out = nullptr; float d1[2048];
    size_t t4zb = 0; double t4[2][3] = {}; long t4n[2] = {};   // zero block bytes in t4in0; prof [decode, batch][host in, NPU, host out], calls
    int pc_hit = 0, pc_miss = 0; double pc_read_mb = 0, pc_write_ms = 0;   // packed-tile disk cache: hits, misses, MB read, ms writing
    long t4_scaled = 0, t4_redo = 0;                                  // tile4 rows pre-scaled for fp16 range (G6NPU_T4_XMAX) / re-run
    void * t4prep = nullptr, * t4prep_g = nullptr, * t4last = nullptr; g6_buf * t4prep_b[3] = {};   // next tile4 request built ahead
    std::unordered_map<void *, void *> t4succ; long t4prep_hit = 0, t4prep_miss = 0;                 // graph -> graph that followed it
    tpl_ex ex;
    void * ex_graph = nullptr;
    bool ex_loop = false; int loop_n = 8;         // looped program on; chunks per batch call
    std::vector<g6_buf *> ex_in1, ex_out1;        // looped program, one-token ring (small buffers: flush cost is per buffer)
    std::vector<g6_buf *> ex_in, ex_out;          // ring of in-flight expert slots
    std::unordered_map<const void *, packed_fc *> fc_cache;   // key: weight data pointer (or first member's, for groups)
    struct group {                                            // weights sharing one input → one NPU call (q|k|v, gate|up)
        std::vector<const ggml_tensor *> w; std::vector<int> off; int ntot = 0; packed_fc * p = nullptr; bool tried = false;
        std::vector<const void *> d, of;                      // the members' data; the data p was packed from
        std::vector<float> x, y; int64_t M = 0; unsigned served = 0;   // last fused result, valid while the input matches
    };
    std::map<std::string, group> groups;                      // "L.attn" / "L.ffn"
    std::unordered_map<const void *, packed_moe *> moe_cache; // key: down_exps data pointer
    std::vector<float> scratch;
    // chaining (manifest `tile4cmd`): per layer c one merged weight buffer [o_c | gate|up_c | down_c | q|k|v_{c+1}] on 1024xD tiles (D = hidden 2048 or 3072),
    // run in decode as ONE command list with the glue (RMSNorm, SwiGLU, rotations) on the NPU control core (kernels/tile4_cmd)
    std::vector<tpl_tile4> cmds;
    struct chain_t { bool tried = false, ok = false, tail = false; g6_buf * buf = nullptr; packed_fc * part[4] = {}; const ggml_tensor * w[7] = {}; const void * d[7] = {};
                     int D = 0, H = 0, Kd = 0, Pd = 0, Qgu = 0, Qqkv = 0, Nqkv = 0; };
    std::map<int, chain_t> chains;
    struct named { const ggml_tensor * t; const void * d; };
    std::unordered_map<std::string, named> wnames;                  // weight name -> tensor and its data (seen by supports_op)
    int chain_w = 0; size_t chain_seen = 0;                         // chain_width()
    std::atomic<bool> exiting{false};
    g6_buf * ch_in0 = nullptr, * ch_in1 = nullptr, * ch_out = nullptr; int ch_H = 0, ch_D = 0; size_t ch_o[16] = {};
    long n_chain = 0, n_tail = 0; double t_chain[3] = {0, 0, 0}, t_tail = 0;
    std::atomic<double> last_use{0};
    bool awake = true;
    std::thread idle;
    int idle_ms = 500;
    double t_pack = 0, t_mm = 0;               // packing; wall time in run_mul_mat (G6NPU_PROF=1 prints at exit)
    double t_moe[2] = {0, 0}, t_wait[2] = {0, 0};   // run_moe wall time without packing / time blocked on the NPU: [decode, batch]
    long n_calls = 0, n_moe[2] = {0, 0}, n_moe_calls[2] = {0, 0};
};
state & S() { static state & s = *new state; return s; }     // never destroyed: a model freed while the process ends still comes by
std::vector<std::string> & attn_dirs() { static std::vector<std::string> d; return d; }   // manifest `attn <dir>` lines (ggml-g6npu-attn.inc)

const tpl_fc * find_fc(int N, int K, int rows) {      // exact N, else the largest template N that divides N (slices)
    const tpl_fc * best = nullptr;
    for (auto & t : S().fcs) {
        if (t.K != K || t.rows != rows) continue;
        if (t.N == N) return &t;
        if (N > t.N && N % t.N == 0 && (!best || t.N > best->N)) best = &t;
    }
    return best;
}
// N is served by one template or by slices of a smaller one; every slice binds one graph per row bucket, and the NPU
// has a limited number of registered graphs (binds started failing around 700 for LFM3-Omni's 15-slice FFN), so cap it.
bool fc_supported(int N, int K) {
    static const int max_slices = getenv("G6NPU_MAX_SLICES") ? atoi(getenv("G6NPU_MAX_SLICES")) : 4;
    const tpl_fc * t = find_fc(N, K, 16); if (t && N / t->N <= max_slices) return true;
    return (!S().tiles.empty() || !S().tiles4.empty()) && N >= 256 && K >= 512;   // tiles (padding waste stays small; tiny matmuls stay on CPU)
}

std::string kernels_dir() {
    if (const char * e = getenv("G6NPU_KERNELS")) return e;
    return "kernels";                                       // relative to the working directory; set G6NPU_KERNELS
}

// ---------------------------------------------------------------- packed int4 tile cache (disk)
// Packing is ~10 ms of CPU per 1024x2048 tile (dequantize, rotate, MSE int4, layout) and depends only on the source weights, the
// tile width, the map and the recipe, so each packed weight is kept as <dir>/<key>.g6t4 (header + the tile bytes) and later loads
// read it back with parallel pread instead of re-quantizing. key = FNV-1a 64 over names, shapes, types, byte sizes and 16 sampled
// 4 KB blocks of every source tensor, TK, the map file hash, the rotation signs and PACK_RECIPE (bump when the quantizer changes).
// G6NPU_PACK_CACHE=<dir> (default $HOME/.cache/g6npu, else /data/local/tmp/g6npu_cache); G6NPU_PACK_CACHE=0 disables it.
// Run as root, new files are handed to the owner of the cache dir's parent so the user can delete them.
constexpr uint32_t PACK_RECIPE = 1;
uint64_t fnv(uint64_t h, const void * p, size_t n) {
    const uint8_t * b = (const uint8_t *) p; for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 0x100000001b3ULL; } return h;
}
uint64_t file_hash(const std::string & path) {
    uint64_t h = 0xcbf29ce484222325ULL; FILE * f = fopen(path.c_str(), "rb"); if (!f) return 0;
    char buf[65536]; size_t n; while ((n = fread(buf, 1, sizeof buf, f)) > 0) h = fnv(h, buf, n);
    fclose(f); return h;
}
struct pack_cache_cfg { std::string dir; uid_t uid = (uid_t) -1; gid_t gid = (gid_t) -1; };
const pack_cache_cfg & pack_cache() {
    static const pack_cache_cfg c = [] {
        pack_cache_cfg r; const char * e = getenv("G6NPU_PACK_CACHE");
        if (e && (!strcmp(e, "0") || !strcmp(e, "off"))) return r;
        const char * home = getenv("HOME");
        const bool hok = home && *home && strcmp(home, "/") != 0;       // su may leave HOME=/ (root's "/.cache" is not writable)
        std::string d = e && *e ? e : hok ? std::string(home) + "/.cache/g6npu" : std::string("/data/local/tmp/g6npu_cache");
        for (size_t i = 1; i <= d.size(); ++i) if (i == d.size() || d[i] == '/') mkdir(d.substr(0, i).c_str(), 0700);
        if (access(d.c_str(), W_OK | X_OK) != 0) { GGML_LOG_WARN("g6npu: pack cache %s not writable — off\n", d.c_str()); return r; }
        struct stat st; const std::string parent = d.substr(0, d.find_last_of('/'));
        if (geteuid() == 0 && !parent.empty() && stat(parent.c_str(), &st) == 0 && st.st_uid != 0) {
            r.uid = st.st_uid; r.gid = st.st_gid; if (chown(d.c_str(), r.uid, r.gid) != 0) { /* keep root-owned */ }
        }
        r.dir = d; return r;
    }();
    return c;
}
struct t4hdr { char magic[8]; uint32_t N, K, TK, Q, P, recipe; uint64_t tws, key; };
template <class F> void par_for(int n, F f);
double cache_margin() {   // free disk left after a cache write (G6NPU_PACK_CACHE_MIN_FREE_MB, default 4096 MB)
    static const double m = (getenv("G6NPU_PACK_CACHE_MIN_FREE_MB") ? atof(getenv("G6NPU_PACK_CACHE_MIN_FREE_MB")) : 4096.0) * 1048576.0; return m;
}
bool rw_all(int fd, char * p, size_t n, off_t off, bool wr) {
    while (n) {
        const ssize_t r = wr ? pwrite(fd, p, n, off) : pread(fd, p, n, off);
        if (r <= 0) return false; p += r; n -= (size_t) r; off += r;
    }
    return true;
}

bool init_state() {
    state & s = S();
    if (getenv("G6NPU_DISABLE")) return false;
    setenv("G6_MPS", "6", 0); setenv("G6_WL_TPU", "6", 0); setenv("G6_WL_MEM", "6", 0); setenv("G6_NOLOCK", "1", 0);
    if (const char * e = getenv("G6NPU_IDLE_MS")) s.idle_ms = atoi(e);
    std::string kd = kernels_dir(); FILE * f = fopen((kd + "/manifest.txt").c_str(), "r");
    if (!f) { no_npu("cannot read %s/manifest.txt (set G6NPU_KERNELS to the folder with the NPU programs)", kd.c_str()); return false; }
    char line[512];
    while (fgets(line, sizeof line, f)) {
        if (line[0] == '#') continue; char kind[16], a[256], b[256]; int N, K, R, C, M;
        if (sscanf(line, "%15s", kind) != 1) continue;
        if (!strcmp(kind, "fc") && sscanf(line, "%*s %d %d %d %d %255s", &N, &K, &R, &C, a) == 5) s.fcs.push_back({N, K, R, C, kd + "/" + a});
        else if (!strcmp(kind, "expert") && sscanf(line, "%*s %d %255s %255s", &M, a, b) == 3) { s.ex.M = M; s.ex.map = kd + "/" + a; s.ex.dir = kd + "/" + b; }
        else if (!strcmp(kind, "exloop") && sscanf(line, "%*s %255s", a) == 1) s.ex.loop_dir = kd + "/" + a;
        else if (!strcmp(kind, "tile") && sscanf(line, "%*s %d %255s", &R, a) == 2) s.tiles.push_back({R, kd + "/" + a});
        else if (!strcmp(kind, "tile4") && sscanf(line, "%*s %d %255s %255s", &R, a, b) == 3) s.tiles4.push_back({R, kd + "/" + a, kd + "/" + b});
        else if (!strcmp(kind, "tile4cmd") && sscanf(line, "%*s %d %255s %255s", &R, a, b) == 3) { tpl_tile4 t{R, kd + "/" + a, kd + "/" + b}; t.cmd = true; s.cmds.push_back(t); }
        else if (!strcmp(kind, "attn") && sscanf(line, "%*s %255s", a) == 1) attn_dirs().push_back(kd + "/" + a);
    }
    fclose(f);
    s.dev = g6_open(6);
    if (!s.dev) { no_npu("the NPU cannot be opened, the [g6eng] lines above say why (LD_LIBRARY_PATH must start with /system/lib64:/vendor/lib64)"); return false; }
    {   // G6NPU_UCLAMP_MIN (0..1024, default 850; 0 = off): uclamp.min on this thread (the one that loads the model and, in llama.cpp's
        // tools, decodes), inherited by every thread created after it. Decode sleeps in NPU waits for most of each token, so without a
        // floor schedutil drops cpu2-5 to ~0.5 GHz and the CPU work between NPU calls runs ~3x slower at -t 1 (LFM2.5: 12.4 vs 15.3-17.3
        // t/s); at -t 4 an idle OpenMP worker spins through the waits instead (~2 W). Needs root (CAP_SYS_NICE); EPERM is ignored.
        const char * e = getenv("G6NPU_UCLAMP_MIN"); const int um = e ? atoi(e) : 850;
        struct { uint32_t size, policy; uint64_t flags; int32_t nice; uint32_t prio; uint64_t rt, dl, per; uint32_t umin, umax; } sa = {};
        sa.size = sizeof sa; sa.flags = 0x08 | 0x10 | 0x20; sa.umin = (uint32_t) std::min(std::max(um, 0), 1024);   // KEEP_POLICY|KEEP_PARAMS|UTIL_CLAMP_MIN
        if (um > 0 && syscall(__NR_sched_setattr, 0, &sa, 0) == 0) GGML_LOG_INFO("g6npu: uclamp.min %u on the decode thread\n", sa.umin);
    }
    for (auto & t : s.fcs) { t.prog = g6_load(s.dev, t.dir.c_str()); if (!t.prog) { no_npu("cannot load the NPU program %s", t.dir.c_str()); return false; } }
    { const char * e = getenv("G6NPU_TILES"); if (e && !strcmp(e, "0")) s.tiles.clear(); }
    for (auto & t : s.tiles) { t.prog = g6_load(s.dev, t.dir.c_str()); if (!t.prog) { no_npu("cannot load the NPU program %s", t.dir.c_str()); s.tiles.clear(); break; } }
    { const char * e = getenv("G6NPU_TILE_BITS"); if ((e && !strcmp(e, "8")) || (getenv("G6NPU_TILES") && !strcmp(getenv("G6NPU_TILES"), "0"))) s.tiles4.clear(); }
    {   // int4 tiles: 1024 x 1024, 2048 and/or 3072 (the map gives the width); programs of one width share one map/layout
        std::map<std::string, g6_i4map *> maps; std::vector<tpl_tile4> ok;
        for (auto & t : s.tiles4) {
            t.prog = g6_load(s.dev, t.dir.c_str()); auto it = maps.find(t.map);
            t.i4 = it != maps.end() ? it->second : (maps[t.map] = g6_i4map_load(t.map.c_str()));
            t.tk = t.i4 ? g6_i4map_K(t.i4) : 0; t.mh = file_hash(t.map);
            if (!t.prog || !t.i4 || g6_i4map_N(t.i4) != 1024 || (t.tk != 1024 && t.tk != 2048 && t.tk != 3072)) { GGML_LOG_WARN("g6npu: int4 tile %s / map %s unusable — skipped\n", t.dir.c_str(), t.map.c_str()); continue; }
            bool clash = false;                    // one packed buffer per weight serves every program of its width: layouts must match
            for (const auto & o : ok) if (o.tk == t.tk && o.mh != t.mh) clash = true;
            if (clash) { GGML_LOG_WARN("g6npu: int4 tile %s uses a different 1024x%d layout (%s) than an earlier tile4 line — skipped\n", t.dir.c_str(), t.tk, t.map.c_str()); continue; }
            ok.push_back(t);
        }
        s.tiles4 = ok;
        std::vector<tpl_tile4> okc;                // command-list programs (chaining): 1024x2048 / 1024x3072, the same layouts as the tile4 lines
        for (auto & t : s.cmds) {
            t.prog = g6_load(s.dev, t.dir.c_str()); auto it = maps.find(t.map);
            t.i4 = it != maps.end() ? it->second : (maps[t.map] = g6_i4map_load(t.map.c_str()));
            t.tk = t.i4 ? g6_i4map_K(t.i4) : 0; t.mh = file_hash(t.map);
            bool clash = false; for (const auto & o : s.tiles4) if (o.tk == t.tk && o.mh != t.mh) clash = true;
            if (!t.prog || !t.i4 || (t.tk != 2048 && t.tk != 3072) || clash) { GGML_LOG_WARN("g6npu: command-list tile %s unusable — skipped\n", t.dir.c_str()); continue; }
            okc.push_back(t);
        }
        s.cmds.clear();                            // a width chains only with an M = 8 program (decode)
        for (const auto & t : okc) { bool m8 = false; for (const auto & u : okc) m8 |= u.tk == t.tk && u.M == 8; if (m8) s.cmds.push_back(t); }
    }
    { unsigned st = 0x7e57a11u; for (int i = 0; i < 2048; ++i) { st = st * 1664525u + 1013904223u; s.d1[i] = (st >> 31) ? -1.0f : 1.0f; } }
    const char * ex = getenv("G6NPU_EXPERTS");
    if (ex && !strcmp(ex, "rot") && s.ex.dir.empty()) no_npu("G6NPU_EXPERTS=rot, but %s/manifest.txt lists no expert program", kd.c_str());
    if (ex && !strcmp(ex, "rot") && !s.ex.dir.empty()) {
        s.ex.rmap = g6_rotmap_load(s.ex.map.c_str()); s.ex.prog = g6_load(s.dev, s.ex.dir.c_str());
        s.experts = s.ex.rmap && s.ex.prog;
        if (!s.experts) no_npu("the MoE experts: cannot load %s or %s", s.ex.map.c_str(), s.ex.dir.c_str());
        const char * el = getenv("G6NPU_EXLOOP");
        if (s.experts && s.ex.M == 16 && !s.ex.loop_dir.empty() && !(el && !strcmp(el, "0"))) {
            s.ex.loop = g6_load(s.dev, s.ex.loop_dir.c_str()); s.ex_loop = s.ex.loop != nullptr;
            if (!s.ex_loop) GGML_LOG_WARN("g6npu: cannot load looped expert program %s — one call per expert\n", s.ex.loop_dir.c_str());
            if (const char * e = getenv("G6NPU_LOOP_N")) s.loop_n = std::max(1, std::min(LOOP_MAXN, atoi(e)));
        }
        // Tachyon: a layer's experts must live in one container (the service copies weights at load, so per-call weight swaps
        // need one container per buffer): only the looped program fits; the rotated experts are wrong on the CPU, so stop.
        if (s.experts && !s.ex_loop && g6_transport(s.dev))
            GGML_ABORT("g6npu: G6NPU_EXPERTS=rot on the Tachyon transport (no root) needs the looped expert program (manifest exloop, "
                       "G6NPU_EXLOOP not 0)");
    }
    s.last_use = now_ms();
    atexit([] { S().exiting = true; });                       // from here on the vendor library may be gone: free nothing on the NPU
    s.idle = std::thread([] {
        state & st = S();
        for (;;) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            std::lock_guard<std::mutex> lk(st.mu);
            if (st.awake && now_ms() - st.last_use > st.idle_ms) { g6_wake(st.dev, 0); st.awake = false; }
        }
    });
    s.idle.detach();
    if (getenv("G6NPU_PROF")) atexit([] { state & st = S();
        for (int b = 0; b < 2; ++b) fprintf(stderr, "[g6npu] prof %s: moe %.1f ms (wait %.1f) %ld nodes %ld calls\n", b ? "batch " : "decode",
                                            st.t_moe[b], st.t_wait[b], st.n_moe[b], st.n_moe_calls[b]);
        for (int b = 0; b < 2; ++b) if (st.t4n[b]) fprintf(stderr, "[g6npu] prof tile4 %s: %ld calls, host-in %.1f ms, npu %.1f ms, host-out %.1f ms\n",
                                                          b ? "batch " : "decode", st.t4n[b], st.t4[b][0], st.t4[b][1], st.t4[b][2]);
        fprintf(stderr, "[g6npu] prof: mul_mat %.1f ms, all calls %ld, pack %.0f ms\n", st.t_mm, st.n_calls, st.t_pack);
        if (st.n_chain) fprintf(stderr, "[g6npu] prof chain: %ld command lists, host-in %.1f ms, npu %.1f ms, host-out %.1f ms (tail: %ld, npu %.1f ms)\n", st.n_chain, st.t_chain[0], st.t_chain[1], st.t_chain[2], st.n_tail, st.t_tail);
        if (st.t4prep_hit || st.t4prep_miss) fprintf(stderr, "[g6npu] prof tile4 prepared requests: %ld used, %ld discarded\n", st.t4prep_hit, st.t4prep_miss);
        if (st.t4_scaled) fprintf(stderr, "[g6npu] prof tile4: %ld token rows pre-scaled into fp16 range (G6NPU_T4_XMAX), %ld re-run after overflow\n", st.t4_scaled, st.t4_redo);
        if (st.pc_hit || st.pc_miss) fprintf(stderr, "[g6npu] prof pack cache: %d hits (%.0f MB read), %d misses (%.0f ms writing)\n", st.pc_hit, st.pc_read_mb, st.pc_miss, st.pc_write_ms); });
    GGML_LOG_INFO("g6npu: Tensor G6 NPU ready: %zu FC templates, experts %s (%s)\n", s.fcs.size(),
                  s.experts ? (s.ex_loop ? "on (rotated, looped)" : "on (rotated)") : "off", kd.c_str());
    return true;
}
bool ready() { static bool ok = init_state(); return ok; }

void wake() { state & s = S(); if (!s.awake) { g6_wake(s.dev, 1); s.awake = true; } s.last_use = now_ms(); }

// ---------------------------------------------------------------- unloading
// Everything packed here is keyed by the address of a weight (or of a KV cache) and by layer names, and llama.cpp gives the same names, and
// often the same addresses, to the next model. So the NPU copies have to go together with the llama.cpp buffer they were made from: the first
// time a buffer is seen its free_buffer is replaced by on_buffer_free(), which drops the copies (drop_range) and then calls the original.
// Works with any llama.cpp tree: llama_model_free() gives the weights back, llama_free() the attention mirrors.
void drop_range(const char * a, const char * e);
struct watch_list { std::mutex mu; std::unordered_map<ggml_backend_buffer_t, void (*)(ggml_backend_buffer_t)> orig; };
watch_list & W() { static watch_list & w = *new watch_list; return w; }
void on_buffer_free(ggml_backend_buffer_t b) {
    void (*orig)(ggml_backend_buffer_t) = nullptr;
    { std::lock_guard<std::mutex> lk(W().mu); auto it = W().orig.find(b); if (it != W().orig.end()) { orig = it->second; W().orig.erase(it); } b->iface.free_buffer = orig; }
    state & s = S();
    if (!s.exiting && b->iface.get_base) { std::lock_guard<std::mutex> lk(s.mu); const char * a = (const char *) b->iface.get_base(b); if (a) drop_range(a, a + b->size); }
    if (orig) orig(b);
}
void watch(const ggml_tensor * t) {
    if (!t) return; if (t->view_src) t = t->view_src;
    ggml_backend_buffer_t b = t->buffer; if (!b) return;
    std::lock_guard<std::mutex> lk(W().mu); if (b->iface.free_buffer == on_buffer_free) return;
    W().orig[b] = b->iface.free_buffer; b->iface.free_buffer = on_buffer_free;
}
void free_packed(packed_fc * p);
void cache_fc(const void * d, packed_fc * p) { auto & e = S().fc_cache[d]; if (e && e != p && !e->cmd) free_packed(e); e = p; }

// ---------------------------------------------------------------- weight packing
// After a weight is packed into its NPU buffer the backend never reads the source again; hand its pages back to the
// kernel (MADV_PAGEOUT: reclaim, data stays valid and faults back in if anything reads it). With llama.cpp's mmap this
// keeps the GGUF out of RAM after load instead of 5.8 GB of file cache sitting next to 4.9 GB of NPU buffers.
// G6NPU_KEEP_SRC=1 disables it.
void release_src(const ggml_tensor * t) {
    static const bool keep = getenv("G6NPU_KEEP_SRC") != nullptr;
    if (keep || !t || !t->data) return;
    const uintptr_t pg = (uintptr_t) sysconf(_SC_PAGESIZE);
    const uintptr_t a = ((uintptr_t) t->data + pg - 1) & ~(pg - 1), b = ((uintptr_t) t->data + ggml_nbytes(t)) & ~(pg - 1);
    if (b > a) madvise((void *) a, b - a, MADV_PAGEOUT);
}
void rows_to_float(const ggml_tensor * t, int64_t r0, int64_t nr, float * out) {
    const int64_t K = t->ne[0]; const char * base = (const char *) t->data;
    if (t->type == GGML_TYPE_F32) { for (int64_t r = 0; r < nr; ++r) memcpy(out + r * K, base + (r0 + r) * t->nb[1], K * sizeof(float)); return; }
    const auto * tr = ggml_get_type_traits(t->type);
    for (int64_t r = 0; r < nr; ++r) tr->to_float(base + (r0 + r) * t->nb[1], out + r * K, K);
}
// rows [r0, r0+nr) of the row-concatenation of ws
void group_rows_to_float(const std::vector<const ggml_tensor *> & ws, int64_t r0, int64_t nr, float * out) {
    int64_t base = 0; const int64_t K = ws[0]->ne[0];
    for (const ggml_tensor * w : ws) {
        const int64_t n = w->ne[1], a = std::max<int64_t>(r0, base), b = std::min<int64_t>(r0 + nr, base + n);
        if (a < b) rows_to_float(w, a - base, b - a, out + (a - r0) * K);
        base += n;
    }
}
// Tiled packing: rows [q*1024, +1024) x columns [p*1024, +1024) of the (row-concatenated) weight -> tile t = q*P + p, zero padded.
// Per-row int8 scale over the whole row (shared by the row's tiles). One buffer, bound once per tile bucket.
packed_fc * pack_tiled(const std::vector<const ggml_tensor *> & ws, int N, int K) {
    state & s = S(); double a = now_ms(); constexpr int T = 1024;
    auto * p = new packed_fc; p->N = N; p->K = K; p->slices = 1; p->nt = N; p->tiled = true;
    p->Q = (N + T - 1) / T; p->P = (K + T - 1) / T; p->tws = g6_pack_i8_size(T, T, 64);
    g6_buf * all = g6_alloc(s.dev, p->tws * p->Q * p->P); GGML_ASSERT(all && "g6npu: tile weight buffer");
    // disk cache <key>.g6t8 (same key recipe as the int4 tiles): a hit = parallel pread instead of ~25 s of CPU packing for an 8B model
    const size_t bytes = p->tws * p->Q * p->P; const pack_cache_cfg & pc = pack_cache(); std::string path;
    t4hdr hd = {}; memcpy(hd.magic, "G6T8C001", 8); hd.N = N; hd.K = K; hd.TK = T; hd.Q = p->Q; hd.P = p->P; hd.recipe = PACK_RECIPE; hd.tws = p->tws;
    if (!pc.dir.empty()) {
        uint64_t key = fnv(0xcbf29ce484222325ULL, &hd, sizeof hd);
        for (const ggml_tensor * w : ws) {
            const size_t nb = ggml_nbytes(w), blk = std::min<size_t>(4096, nb);
            key = fnv(key, w->name, strlen(w->name)); key = fnv(key, w->ne, sizeof w->ne); key = fnv(key, &w->type, sizeof w->type); key = fnv(key, &nb, sizeof nb);
            for (int i = 0; i < 16; ++i) key = fnv(key, (const char *) w->data + (size_t) ((double) (nb - blk) * i / 15), blk);
        }
        hd.key = key; char name[32]; snprintf(name, sizeof name, "/%016llx.g6t8", (unsigned long long) key); path = pc.dir + name;
    }
    bool hit = false;
    if (!path.empty()) {
        const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC); struct stat st; t4hdr fh;
        if (fd >= 0 && fstat(fd, &st) == 0 && (size_t) st.st_size == sizeof fh + bytes && rw_all(fd, (char *) &fh, sizeof fh, 0, false) && !memcmp(&fh, &hd, sizeof fh)) {
            std::atomic<bool> good{true}; char * dst = (char *) all->host;
            par_for(p->Q * p->P, [&](int t) { if (!rw_all(fd, dst + (size_t) t * p->tws, p->tws, (off_t) (sizeof fh + (size_t) t * p->tws), false)) good = false; });
            hit = good; posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
            if (hit) { s.pc_hit++; s.pc_read_mb += bytes / 1048576.0; }
        }
        if (fd >= 0) close(fd);
    }
    if (!hit) {
        par_for(p->Q, [&](int qi) {                                  // one 1024-row band per work item
            std::vector<float> fw((size_t) T * K); std::vector<int8_t> q((size_t) T * K), tq((size_t) T * T); std::vector<float> sc(T);
            const int r0 = qi * T, nr = std::min(T, N - r0);
            group_rows_to_float(ws, r0, nr, fw.data());
            g6_quant_i8_rows(fw.data(), nr, K, q.data(), sc.data());
            for (int r = nr; r < T; ++r) sc[r] = 1.0f;
            for (int pi = 0; pi < p->P; ++pi) {
                const int c0 = pi * T, nc = std::min(T, K - c0); std::fill(tq.begin(), tq.end(), 0);
                for (int r = 0; r < nr; ++r) memcpy(tq.data() + (size_t) r * T, q.data() + (size_t) r * K + c0, nc);
                g6_pack_i8((char *) all->host + (size_t) (qi * p->P + pi) * p->tws, tq.data(), sc.data(), T, T, 64, 1.0f / 127.0f);
            }
        });
        if (!path.empty()) {
            const double w0 = now_ms(); struct statvfs vf; static bool warned = false;
            const bool room = statvfs(pc.dir.c_str(), &vf) == 0 && (double) vf.f_bavail * vf.f_frsize > bytes + cache_margin();
            const std::string tmp = path + ".tmp" + std::to_string(getpid());
            const int fd = room ? open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600) : -1;
            bool ok = fd >= 0 && rw_all(fd, (char *) &hd, sizeof hd, 0, true) && rw_all(fd, (char *) all->host, bytes, sizeof hd, true);
            if (fd >= 0) { posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED); ok = close(fd) == 0 && ok; }
            if (ok && rename(tmp.c_str(), path.c_str()) == 0) { if (pc.uid != (uid_t) -1 && chown(path.c_str(), pc.uid, pc.gid) != 0) { /* stays root-owned */ } }
            else { if (fd >= 0) unlink(tmp.c_str()); if (!warned) { warned = true; GGML_LOG_WARN("g6npu: pack cache write to %s failed (%s) — packing each load\n", pc.dir.c_str(), room ? "I/O" : "disk nearly full"); } }
            s.pc_miss++; s.pc_write_ms += now_ms() - w0;
        }
    }
    g6_flush(all); p->p1.push_back(all); std::vector<fc_graph> gs;
    for (auto & t : s.tiles) {
        void * g = g6_bind_buf(s.dev, t.prog, all);
        if (!g) GGML_ABORT("g6npu: bind %s failed for %s (too many NPU graphs registered?)", t.dir.c_str(), ws[0]->name);
        gs.push_back({t.rows, g, nullptr, nullptr});
    }
    g6_release_host(s.dev, all);                                  // Tachyon: the service has its own copy now (direct: no-op)
    p->graphs.push_back(gs);
    for (const ggml_tensor * t : ws) release_src(t);
    s.t_pack += now_ms() - a; if (ws.size() == 1) s.fc_cache[ws[0]->data] = p;
    G6LOG("packed %s%s [%d x %d] as %d x %d tiles in %.0f ms\n", ws[0]->name, ws.size() > 1 ? " +group" : "", N, K, p->Q, p->P, now_ms() - a);
    return p;
}
// 2048-point Walsh-Hadamard, NEON, register-blocked (stages 1-8 in 16-float blocks, then radix-4 pairs, then 1024).
// Same butterflies in the same order as the scalar loop, so results are bit-identical to it.
inline void bf4(float32x4_t & a, float32x4_t & b) { const float32x4_t u = vaddq_f32(a, b), v = vsubq_f32(a, b); a = u; b = v; }
inline float32x4_t wht4(float32x4_t t) {                    // stages h = 1, 2 inside one vector: s + v * (+-1) is exact
    static const float32x4_t m1 = { 1, -1, 1, -1 }, m2 = { 1, 1, -1, -1 };
    t = vfmaq_f32(vrev64q_f32(t), t, m1); return vfmaq_f32(vextq_f32(t, t, 2), t, m2);
}
// y = H_n (d ⊙ x) * r for n = 1024 or 2048 (d = nullptr: no sign flip; x may equal y)
void fwht(const float * x, const float * d, float r, float * y, int n = 2048) {
    for (int i = 0; i < n; i += 16) {
        float32x4_t v[4];
        for (int k = 0; k < 4; ++k) { float32x4_t t = vld1q_f32(x + i + 4 * k); if (d) t = vmulq_f32(t, vld1q_f32(d + i + 4 * k)); v[k] = wht4(t); }
        bf4(v[0], v[1]); bf4(v[2], v[3]); bf4(v[0], v[2]); bf4(v[1], v[3]);
        for (int k = 0; k < 4; ++k) vst1q_f32(y + i + 4 * k, v[k]);
    }
    int h = 16;
    for (; 4 * h <= n; h <<= 2)
        for (int i = 0; i < n; i += 4 * h)
            for (int j = i; j < i + h; j += 4) {
                float32x4_t a = vld1q_f32(y + j), b = vld1q_f32(y + j + h), c = vld1q_f32(y + j + 2 * h), e = vld1q_f32(y + j + 3 * h);
                bf4(a, b); bf4(c, e); bf4(a, c); bf4(b, e);
                vst1q_f32(y + j, a); vst1q_f32(y + j + h, b); vst1q_f32(y + j + 2 * h, c); vst1q_f32(y + j + 3 * h, e);
            }
    const float32x4_t vr = vdupq_n_f32(r);
    if (h < n) { for (int j = 0; j < h; j += 4) { const float32x4_t a = vld1q_f32(y + j), b = vld1q_f32(y + j + h);   // last stage (h = n/2) + scale
                     vst1q_f32(y + j, vmulq_f32(vaddq_f32(a, b), vr)); vst1q_f32(y + j + h, vmulq_f32(vsubq_f32(a, b), vr)); } }
    else for (int j = 0; j < n; j += 4) vst1q_f32(y + j, vmulq_f32(vld1q_f32(y + j), vr));
}
// x' = H (d1 * x) for one tk-wide K slice (zero padded past n): tk = 2048 one 2048-point Hadamard / sqrt(2048); tk = 1024 or 3072
// 1024-point blocks / 32 with signs d1[0..1023], d1[1024..2047], d1[0..1023] (any fixed orthogonal map works: weights and
// activations get the same one)
void rot_slice(const float * x, int n, int tk, float * y) {
    if (n < tk) { memcpy(y, x, (size_t) n * 4); memset(y + n, 0, (size_t) (tk - n) * 4); x = y; }
    if (tk == 2048) { fwht(x, S().d1, 0.022097087f, y, 2048); return; }
    for (int b = 0; b < tk; b += 1024) fwht(x + b, S().d1 + (b & 1024), 0.03125f, y + b, 1024);
}
void q4row_mse(const float * x, int n, int8_t * q, float * s) {    // symmetric int4, scale from {1,.9,.8,.7,.6} x max/7 by MSE; n % 16 == 0
    float32x4_t am = vdupq_n_f32(0); for (int k = 0; k < n; k += 4) am = vmaxq_f32(am, vabsq_f32(vld1q_f32(x + k)));
    const float amax = vmaxvq_f32(am);
    static const float F[5] = { 1.0f, 0.9f, 0.8f, 0.7f, 0.6f }; float best = INFINITY, bs = 0;
    const float32x4_t lo = vdupq_n_f32(-8.0f), hi = vdupq_n_f32(7.0f);
    for (int f = 0; f < 5 && amax > 0; ++f) {
        const float sc = amax * F[f] / 7; const float32x4_t vs = vdupq_n_f32(sc), vi = vdupq_n_f32(1 / sc); float32x4_t e0 = vdupq_n_f32(0), e1 = e0;
        for (int k = 0; k < n; k += 8) {
            const float32x4_t x0 = vld1q_f32(x + k), x1 = vld1q_f32(x + k + 4);
            const float32x4_t c0 = vminq_f32(hi, vmaxq_f32(lo, vrndnq_f32(vmulq_f32(x0, vi)))), c1 = vminq_f32(hi, vmaxq_f32(lo, vrndnq_f32(vmulq_f32(x1, vi))));
            const float32x4_t d0 = vfmsq_f32(x0, c0, vs), d1 = vfmsq_f32(x1, c1, vs); e0 = vfmaq_f32(e0, d0, d0); e1 = vfmaq_f32(e1, d1, d1);
        }
        const float ef = vaddvq_f32(vaddq_f32(e0, e1)); if (ef < best) { best = ef; bs = sc; }
    }
    const float32x4_t vi = vdupq_n_f32(bs > 0 ? 1 / bs : 0);
    for (int k = 0; k < n; k += 16) {
        int32x4_t c[4]; for (int i = 0; i < 4; ++i) c[i] = vcvtq_s32_f32(vminq_f32(hi, vmaxq_f32(lo, vrndnq_f32(vmulq_f32(vld1q_f32(x + k + 4 * i), vi)))));
        const int16x8_t a = vcombine_s16(vmovn_s32(c[0]), vmovn_s32(c[1])), b = vcombine_s16(vmovn_s32(c[2]), vmovn_s32(c[3]));
        vst1q_s8(q + k, vcombine_s8(vmovn_s16(a), vmovn_s16(b)));
    }
    *s = bs > 0 ? bs : 1.0f;
}
// row r, columns [c0, c0+nc) of the row-concatenation of ws, as f32 (c0 is a multiple of every block size: 2048-aligned)
void group_row_cols(const std::vector<const ggml_tensor *> & ws, int64_t r, int64_t c0, int64_t nc, float * out) {
    for (const ggml_tensor * w : ws) {
        if (r >= w->ne[1]) { r -= w->ne[1]; continue; }
        const char * row = (const char *) w->data + r * w->nb[1] + ggml_row_size(w->type, c0);
        if (w->type == GGML_TYPE_F32) memcpy(out, row, (size_t) nc * 4); else ggml_get_type_traits(w->type)->to_float(row, out, nc);
        return;
    }
}
// Run f(i) for i in [0, n) on worker threads. The threads first widen their CPU affinity (a --cpu-strict caller is pinned to
// one core and new threads inherit that); the kernel clips the mask to the process cpuset. G6NPU_PACK_THREADS (default 6).
template <class F> void par_for(int n, F f) {
    static const int nth = [] { const char * e = getenv("G6NPU_PACK_THREADS"); const int h = (int) std::thread::hardware_concurrency();
                                return std::max(1, e ? atoi(e) : std::min(6, h > 0 ? h : 4)); }();
    std::atomic<int> next{0}; auto work = [&] {
        cpu_set_t cs; CPU_ZERO(&cs); for (int c = 0; c < CPU_SETSIZE; ++c) CPU_SET(c, &cs); sched_setaffinity(0, sizeof cs, &cs);
        for (int i; (i = next++) < n;) f(i);
    };
    std::vector<std::thread> th; for (int t = 0; t < std::min(nth, n); ++t) th.emplace_back(work);
    for (auto & t : th) t.join();
}
// int4 tiles: rows [q*1024, +1024) x K slice [p*TK, +TK) -> tile t = q*P + p, each row slice rotated + int4 per-row scale.
// Width TK (1024, 2048, 3072: whichever maps the manifest has) = the fewest estimated NPU microseconds for this K: passes x
// (8 + 9.3 x TK/1024) (fit to tile4_run on G6, 12-10: a 1024x2048 pass ~26.6 us, 1024x3072 ~35.9 us; padding costs weight time,
// extra passes cost pass time): K = 3072/5120/6144 -> 3072 (3072x16384 0.75 vs 1.07 ms padded), K = 2048/4096/7168/8192 -> 2048.
// G6NPU_TILE_K forces one width.
// Pack ws (rows concatenated, [N, K]) as Q x P int4 1024 x TK tiles into dst (tile t = q * P + p at dst + t * tws), through the
// <key>.g6t4 disk cache. Returns true on a cache hit.
bool pack_t4_into(const std::vector<const ggml_tensor *> & ws, int N, int K, int TK, const g6_i4map * i4, uint64_t mh, char * dst, size_t tws, int Q, int P) {
    state & s = S(); constexpr int T = 1024; const size_t bytes = tws * Q * P;
    // disk cache: key over the sources + recipe; hit = parallel pread of the tile bytes, miss = pack then write
    const pack_cache_cfg & pc = pack_cache(); std::string path; uint64_t key = 0xcbf29ce484222325ULL;
    t4hdr hd = {}; memcpy(hd.magic, "G6T4C001", 8); hd.N = N; hd.K = K; hd.TK = TK; hd.Q = Q; hd.P = P; hd.recipe = PACK_RECIPE; hd.tws = tws;
    if (!pc.dir.empty()) {
        key = fnv(key, &hd, sizeof hd); key = fnv(key, &mh, sizeof mh); key = fnv(key, s.d1, sizeof s.d1);
        for (const ggml_tensor * w : ws) {
            const size_t nb = ggml_nbytes(w), blk = std::min<size_t>(4096, nb);
            key = fnv(key, w->name, strlen(w->name)); key = fnv(key, w->ne, sizeof w->ne); key = fnv(key, &w->type, sizeof w->type); key = fnv(key, &nb, sizeof nb);
            for (int i = 0; i < 16; ++i) key = fnv(key, (const char *) w->data + (size_t) ((double) (nb - blk) * i / 15), blk);
        }
        hd.key = key; char name[32]; snprintf(name, sizeof name, "/%016llx.g6t4", (unsigned long long) key); path = pc.dir + name;
    }
    bool hit = false;
    if (!path.empty()) {
        const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC); struct stat st; t4hdr fh;
        if (fd >= 0 && fstat(fd, &st) == 0 && (size_t) st.st_size == sizeof fh + bytes && rw_all(fd, (char *) &fh, sizeof fh, 0, false) && !memcmp(&fh, &hd, sizeof fh)) {
            std::atomic<bool> good{true};
            par_for(Q * P, [&](int t) { if (!rw_all(fd, dst + (size_t) t * tws, tws, (off_t) (sizeof fh + (size_t) t * tws), false)) good = false; });
            hit = good; posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
            if (hit) { s.pc_hit++; s.pc_read_mb += bytes / 1048576.0; }
        }
        if (fd >= 0) close(fd);
    }
    if (!hit) {
        par_for(Q * P, [&](int t) {                       // one tile per work item
            const int qi = t / P, pi = t % P, r0 = qi * T, nr = std::min(T, N - r0), c0 = pi * TK, nc = std::min(TK, K - c0);
            std::vector<float> xr(TK), y(TK); std::vector<int8_t> q((size_t) T * TK); std::vector<float> sc(T);
            for (int r = 0; r < T; ++r) {
                if (r >= nr) { memset(q.data() + (size_t) r * TK, 0, TK); sc[r] = 1.0f; continue; }
                group_row_cols(ws, r0 + r, c0, nc, xr.data()); rot_slice(xr.data(), nc, TK, y.data()); q4row_mse(y.data(), TK, q.data() + (size_t) r * TK, &sc[r]);
            }
            g6_pack_i4(dst + (size_t) t * tws, i4, q.data(), sc.data());
        });
        if (!path.empty()) {                                       // write <key>.g6t4 via a temp file; skip when the disk is nearly full
            const double w0 = now_ms(); struct statvfs vf; static bool warned = false;
            const bool room = statvfs(pc.dir.c_str(), &vf) == 0 && (double) vf.f_bavail * vf.f_frsize > bytes + cache_margin();
            const std::string tmp = path + ".tmp" + std::to_string(getpid());
            const int fd = room ? open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600) : -1;
            bool ok = fd >= 0 && rw_all(fd, (char *) &hd, sizeof hd, 0, true) && rw_all(fd, dst, bytes, sizeof hd, true);
            if (fd >= 0) { posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED); ok = close(fd) == 0 && ok; }
            if (ok && rename(tmp.c_str(), path.c_str()) == 0) { if (pc.uid != (uid_t) -1 && chown(path.c_str(), pc.uid, pc.gid) != 0) { /* stays root-owned */ } }
            else { if (fd >= 0) unlink(tmp.c_str()); if (!warned) { warned = true; GGML_LOG_WARN("g6npu: pack cache write to %s failed (%s) — packing each load\n", pc.dir.c_str(), room ? "I/O" : "disk nearly full"); } }
            s.pc_miss++; s.pc_write_ms += now_ms() - w0;
        }
    }
    return hit;
}
packed_fc * pack_tiled4(const std::vector<const ggml_tensor *> & ws, int N, int K) {
    state & s = S(); double a = now_ms(); constexpr int T = 1024;
    static const int force = getenv("G6NPU_TILE_K") ? atoi(getenv("G6NPU_TILE_K")) : 0;
    int TK = 0, mbig = 0; double best = 1e30;                  // only widths that have the largest batch bucket (else prefill loops)
    for (const auto & t : s.tiles4) mbig = std::max(mbig, t.M);
    for (const auto & t : s.tiles4) {
        bool big = false; for (const auto & u : s.tiles4) big |= u.tk == t.tk && u.M == mbig;
        if (!big) continue;
        const double c = (double) ((K + t.tk - 1) / t.tk) * (8.0 + 9.3 * t.tk / 1024);
        if (c < best - 1e-6 || (c < best + 1e-6 && t.tk > TK)) { best = c; TK = t.tk; }
    }
    for (const auto & t : s.tiles4) if (t.tk == force) TK = force;
    const g6_i4map * i4 = nullptr; uint64_t mh = 0; for (const auto & t : s.tiles4) if (t.tk == TK) { i4 = t.i4; mh = t.mh; break; }
    auto * p = new packed_fc; p->N = N; p->K = K; p->slices = 1; p->nt = N; p->tiled = true; p->bits = 4; p->tk = TK;
    p->Q = (N + T - 1) / T; p->P = (K + TK - 1) / TK; p->tws = g6_i4map_p1_size(i4);
    const size_t bytes = p->tws * p->Q * p->P;
    g6_buf * all = g6_alloc(s.dev, bytes); GGML_ASSERT(all && "g6npu: int4 tile weight buffer");
    const bool hit = pack_t4_into(ws, N, K, TK, i4, mh, (char *) all->host, p->tws, p->Q, p->P);
    g6_flush(all); p->p1.push_back(all); std::vector<fc_graph> gs;
    for (auto & t : s.tiles4) {
        if (t.tk != TK) continue;
        void * g = g6_bind_buf(s.dev, t.prog, all);
        if (!g) GGML_ABORT("g6npu: bind %s failed for %s (too many NPU graphs registered?)", t.dir.c_str(), ws[0]->name);
        gs.push_back({2 * t.M, g, nullptr, nullptr});              // rows in hi/lo units like the int8 buckets (2 per token)
    }
    g6_release_host(s.dev, all);                                  // Tachyon: the service has its own copy now (direct: no-op)
    p->graphs.push_back(gs);
    for (const ggml_tensor * t : ws) release_src(t);
    s.t_pack += now_ms() - a; if (ws.size() == 1) s.fc_cache[ws[0]->data] = p;
    G6LOG("packed %s%s [%d x %d] as %d x %d int4 1024x%d tiles in %.0f ms%s\n", ws[0]->name, ws.size() > 1 ? " +group" : "", N, K, p->Q, p->P, TK, now_ms() - a, hit ? " (cache)" : "");
    return p;
}
// ---------------------------------------------------------------- chaining (manifest `tile4cmd`)
// Chain c = [o_c | gate|up_c | down_c | q|k|v_{c+1}] packed back to back in ONE weight buffer on 1024xD tiles, D = the hidden size
// (2048 or 3072, with a tile4cmd program of that width; down's K padded to a multiple of D). Each part is a view (base offset) used by
// prefill (NOP-offset record + one grid) and by the decode command list (run_chain: all four grids + RMSNorm/SwiGLU glue on the NPU
// control core in one call; the glue ops' rotation is one D-slice). G6NPU_CHAIN=0 turns it off.
bool chain_enabled() { static const bool off = getenv("G6NPU_CHAIN") && !strcmp(getenv("G6NPU_CHAIN"), "0"); return !off && !S().cmds.empty(); }
const ggml_tensor * wname(int L, const char * role) {
    auto & m = S().wnames; auto it = m.find("blk." + std::to_string(L) + "." + role + ".weight"); return it == m.end() ? nullptr : it->second.t;
}
int last_layer() {                                              // highest L with blk.L.attn_output among the weights seen
    int m = -1; for (const auto & kv : S().wnames) { int L; char r[64]; if (sscanf(kv.first.c_str(), "blk.%d.%63[^.].weight", &L, r) == 2 && !strcmp(r, "attn_output")) m = std::max(m, L); }
    return m;
}
// Hidden size the chains run at: the first dense layer seen with o [D, D], ffn_gate [D, *], ffn_down [*, D] and a tile4cmd program of
// width D; 0 = none (yet). Gates the glue ops (supports_op), so models without such layers (MoE, hybrids) keep them on the CPU backend.
int chain_width() {
    state & s = S(); int & w = s.chain_w;                        // forgotten when a model goes (drop_range)
    if (w || s.wnames.size() == s.chain_seen) return w;
    s.chain_seen = s.wnames.size();
    for (const auto & kv : s.wnames) {
        int L; char r[64]; if (sscanf(kv.first.c_str(), "blk.%d.%63[^.].weight", &L, r) != 2 || strcmp(r, "attn_output")) continue;
        const ggml_tensor * o = kv.second.t, * g = wname(L, "ffn_gate"), * dn = wname(L, "ffn_down"); const int D = (int) o->ne[0];
        if (!g || !dn || o->ne[1] != D || g->ne[0] != D || dn->ne[1] != D) continue;
        for (const auto & t : s.cmds) if (t.tk == D) { w = D; return w; }
    }
    return 0;
}
const ggml_tensor * head_weight() {                             // the vocab head: output.weight, or the tied token_embd.weight (TENSOR_DUPLICATED)
    auto & m = S().wnames; auto it = m.find("output.weight"); if (it != m.end()) return it->second.t;
    it = m.find("token_embd.weight"); return it == m.end() ? nullptr : it->second.t;
}
// Chain c < last layer: [o_c | gate|up_c | down_c | q|k|v_{c+1}]; tail chain c = last layer: [o | gate|up | down | vocab head].
int chain_part(const ggml_tensor * w0, int nmem, int & c) {   // which chain / part a (group's first) weight belongs to, or -1
    if (w0 && nmem == 1 && w0 == head_weight()) { c = last_layer(); return c >= 0 ? 3 : -1; }
    int L; char role[64]; if (!w0 || sscanf(w0->name, "blk.%d.%63[^.].weight", &L, role) != 2) return -1;
    if (!strcmp(role, "attn_output") && nmem == 1) { c = L; return 0; }
    if (!strcmp(role, "ffn_gate") && nmem == 2) { c = L; return 1; }
    if (!strcmp(role, "ffn_down") && nmem == 1) { c = L; return 2; }
    if (!strcmp(role, "attn_q") && nmem == 3 && L >= 1) { c = L - 1; return 3; }
    return -1;
}
bool build_chain(int c) {
    state & s = S(); auto & ch = s.chains[c]; const double a = now_ms(); constexpr int T = 1024;
    static const bool tail_off = getenv("G6NPU_CHAIN_TAIL") && !strcmp(getenv("G6NPU_CHAIN_TAIL"), "0");
    const bool tail = c == last_layer();
    if (tail && tail_off) return false;
    const ggml_tensor * w[7] = { wname(c, "attn_output"), wname(c, "ffn_gate"), wname(c, "ffn_up"), wname(c, "ffn_down"),
                                 tail ? head_weight() : wname(c + 1, "attn_q"), tail ? nullptr : wname(c + 1, "attn_k"), tail ? nullptr : wname(c + 1, "attn_v") };
    for (int i = 0; i < (tail ? 5 : 7); ++i) if (!w[i]) return false;
    const int H = (int) w[1]->ne[1], D = (int) w[0]->ne[0], TK = D;
    if (w[0]->ne[0] != D || w[0]->ne[1] != D || w[1]->ne[0] != D || w[2]->ne[0] != D || w[2]->ne[1] != H || w[3]->ne[0] != H || w[3]->ne[1] != D ||
        w[4]->ne[0] != D || (!tail && (w[5]->ne[0] != D || w[6]->ne[0] != D)) || H % 1024) return false;
    const tpl_tile4 * t3 = nullptr; for (const auto & t : s.cmds) if (t.tk == TK) { t3 = &t; break; }
    if (!t3) return false;
    struct part { std::vector<const ggml_tensor *> ws; int N, K, Q = 0, P = 0; } pt[4] = {
        {{w[0]}, D, D}, {{w[1], w[2]}, 2 * H, D}, {{w[3]}, D, H},
        tail ? part{{w[4]}, (int) w[4]->ne[1], D} : part{{w[4], w[5], w[6]}, (int) (w[4]->ne[1] + w[5]->ne[1] + w[6]->ne[1]), D} };
    const size_t tws = g6_i4map_p1_size(t3->i4); size_t tiles = 0;
    for (auto & q : pt) { q.Q = (q.N + T - 1) / T; q.P = (q.K + TK - 1) / TK; tiles += (size_t) q.Q * q.P; }
    g6_buf * buf = g6_alloc(s.dev, tiles * tws); if (!buf) { GGML_LOG_WARN("g6npu: chain %d: no memory for the merged weights\n", c); return false; }
    size_t off = 0; int hits = 0;
    for (auto & q : pt) { hits += pack_t4_into(q.ws, q.N, q.K, TK, t3->i4, t3->mh, (char *) buf->host + off, tws, q.Q, q.P); off += (size_t) q.Q * q.P * tws; }
    g6_flush(buf); std::vector<fc_graph> gs;
    for (const auto & t : s.cmds) {
        if (t.tk != TK) continue;
        void * g = g6_bind_buf(s.dev, t.prog, buf);
        if (!g) GGML_ABORT("g6npu: bind %s failed for chain %d (too many NPU graphs registered?)", t.dir.c_str(), c);
        gs.push_back({2 * t.M, g, nullptr, nullptr});
    }
    g6_release_host(s.dev, buf);                                  // Tachyon: the service has its own copy now (direct: no-op)
    off = 0;
    for (int i = 0; i < 4; ++i) {
        auto * v = new packed_fc; v->N = pt[i].N; v->K = pt[i].K; v->slices = 1; v->nt = v->N; v->tiled = true; v->bits = 4; v->tk = TK;
        v->Q = pt[i].Q; v->P = pt[i].P; v->tws = tws; v->p1.push_back(buf); v->graphs.push_back(gs); v->base = off; v->cmd = true;
        ch.part[i] = v; off += (size_t) v->Q * v->P * tws;
        for (const ggml_tensor * t : pt[i].ws) release_src(t);
    }
    cache_fc(w[0]->data, ch.part[0]); cache_fc(w[3]->data, ch.part[2]); if (tail) cache_fc(w[4]->data, ch.part[3]);
    for (int i = 0; i < 7; ++i) { ch.w[i] = w[i]; ch.d[i] = w[i] ? w[i]->data : nullptr; watch(w[i]); }
    ch.tail = tail;
    ch.buf = buf; ch.D = D; ch.H = H; ch.Pd = pt[2].P; ch.Kd = pt[2].P * TK; ch.Qgu = pt[1].Q; ch.Qqkv = pt[3].Q; ch.Nqkv = pt[3].N;
    s.t_pack += now_ms() - a;
    G6LOG("chain %d: %s .. %s in one buffer (%zu tiles, %.0f MB, %d/4 parts from cache) in %.0f ms\n", c, w[0]->name, tail ? "vocab head (tail)" : ("q|k|v " + std::to_string(c + 1)).c_str(), tiles, tiles * tws / 1048576.0, hits, now_ms() - a);
    return true;
}
packed_fc * chain_view(const std::vector<const ggml_tensor *> & ws) {
    if (!chain_enabled()) return nullptr; int c; const int part = chain_part(ws[0], (int) ws.size(), c); if (part < 0) return nullptr;
    auto & ch = S().chains[c]; if (!ch.tried) { ch.tried = true; ch.ok = build_chain(c); }
    if (!ch.ok) return nullptr;
    static const int first[4] = { 0, 1, 3, 4 };                        // ws must be exactly the part's members, in order
    for (size_t i = 0; i < ws.size(); ++i) if (ws[i] != ch.w[first[part] + i]) return nullptr;
    return ch.part[part];
}
packed_fc * pack_fc_multi(const std::vector<const ggml_tensor *> & ws) {
    state & s = S(); const ggml_tensor * w = ws[0]; auto it = s.fc_cache.find(w->data); if (it != s.fc_cache.end() && ws.size() == 1) return it->second;
    for (auto * t : ws) watch(t);
    if (packed_fc * v = chain_view(ws)) return v;
    int N = 0; const int K = (int) w->ne[0]; for (auto * t : ws) { if ((int) t->ne[0] != K) return nullptr; N += (int) t->ne[1]; }
    const tpl_fc * t16 = find_fc(N, K, 16), * t128 = find_fc(N, K, 128);
    if (!t16 || (ws.size() > 1 && t16->N != N)) {                                                                       // groups need an exact template
        // G6NPU_T8_MATCH=<regex>: weights whose name matches use int8 tiles even when int4 tiles are available (accuracy-sensitive
        // layers; the manifest then needs both "tile" and "tile4" lines)
        static const char * t8m = getenv("G6NPU_T8_MATCH"); static const std::regex t8re(t8m ? t8m : "^$");
        if (t8m && !s.tiles.empty()) for (auto * t : ws) if (std::regex_search(t->name, t8re)) return pack_tiled(ws, N, K);
        return !s.tiles4.empty() ? pack_tiled4(ws, N, K) : s.tiles.empty() ? nullptr : pack_tiled(ws, N, K);
    }
    double a = now_ms(); auto * p = new packed_fc; p->N = N; p->K = K; p->nt = t16->N; p->slices = N / t16->N;
    std::vector<float> fw((size_t) p->nt * K); std::vector<int8_t> q((size_t) p->nt * K); std::vector<float> sc(p->nt);
    for (int sl = 0; sl < p->slices; ++sl) {
        group_rows_to_float(ws, (int64_t) sl * p->nt, p->nt, fw.data());
        g6_quant_i8_rows(fw.data(), p->nt, K, q.data(), sc.data());
        g6_buf * b = g6_alloc(s.dev, g6_pack_i8_size(p->nt, K, t16->chunk));
        g6_pack_i8(b->host, q.data(), sc.data(), p->nt, K, t16->chunk, 1.0f / 127.0f); g6_flush(b);
        p->p1.push_back(b); std::vector<fc_graph> gs;
        for (const tpl_fc * t : {find_fc(N, K, 2), t16, t128}) {
            if (!t || t->chunk != t16->chunk || t->N != t16->N) continue;      // buckets share one packed copy (same slice N + layout)
            void * g = g6_bind_buf(s.dev, t->prog, b);
            if (!g) GGML_ABORT("g6npu: bind %s failed for %s (too many NPU graphs registered? lower G6NPU_MAX_SLICES or add a template for this shape)", t->dir.c_str(), w->name);
            gs.push_back({t->rows, g, g6_alloc(s.dev, g6_in_size(g, 0)), g6_alloc(s.dev, g6_out_size(g, 0))});
        }
        g6_release_host(s.dev, b);                                // Tachyon: the service has its own copy now (direct: no-op)
        p->graphs.push_back(gs);
    }
    for (const ggml_tensor * t : ws) release_src(t);
    s.t_pack += now_ms() - a; if (ws.size() == 1) s.fc_cache[w->data] = p;
    G6LOG("packed %s%s [%d x %d] (%d slice%s) in %.0f ms\n", w->name, ws.size() > 1 ? " +group" : "", N, K, p->slices, p->slices > 1 ? "s" : "", now_ms() - a);
    return p;
}
packed_fc * pack_fc(const ggml_tensor * w) { return pack_fc_multi({w}); }

// ---------------------------------------------------------------- MUL_MAT
void hilo_row(const float * x, int K, int8_t * hi, int8_t * lo, float * m_out) {
    float m = 0; for (int k = 0; k < K; ++k) m = std::max(m, std::fabs(x[k]));
    if (m == 0) { memset(hi, 0, K); memset(lo, 0, K); *m_out = 0; return; }
    const float inv = 127.f / m;
    for (int k = 0; k < K; ++k) {
        float v = x[k] * inv, h = nearbyintf(v); h = std::max(-127.f, std::min(127.f, h));
        float l = nearbyintf((v - h) * 128.f); hi[k] = (int8_t) h; lo[k] = (int8_t) std::max(-127.f, std::min(127.f, l));
    }
    *m_out = m;
}
// Y[t] (row stride ys bytes) = W X[t] (row stride xs bytes) for t < M, W = the packed (possibly grouped) weight [N, K]
g6_buf * grow(g6_buf *& b, size_t n) {                        // shared scratch, reallocated when a larger one is needed
    if (!b || b->size < n) { if (b) g6_buf_free(b); b = g6_alloc(S().dev, n); GGML_ASSERT(b && "g6npu: tile scratch"); g6_flush(b); }   // no dirty CPU lines left
    return b;
}
// Tiled: per bucket call, x blocks [rows][1024] per K slice (token t -> rows 2t hi, 2t+1 lo, own scale per slice) after a
// 4 KB control block; outputs Q*P blocks; y[t][q*1024 + j] = sum_p m[t][p] * (hi + lo / 128).
void fc_compute_tiled(packed_fc * p, const float * X, size_t xs_, int64_t M, float * Y, size_t ys) {
    state & s = S(); constexpr int T = 1024; const int K = p->K, N = p->N, Q = p->Q, P = p->P; const auto & gs = p->graphs[0];
    std::vector<float> m; std::vector<float> xr(T);
    for (int64_t t0 = 0; t0 < M;) {
        const int64_t rem = M - t0; int gi = -1, gmax = 0;
        for (size_t i = 0; i < gs.size(); ++i) {
            if (gs[i].rows > gs[gmax].rows) gmax = (int) i;
            if (gs[i].rows >= rem * 2 && (gi < 0 || gs[i].rows < gs[gi].rows)) gi = (int) i;
        }
        if (gi < 0) gi = gmax;
        const int rows = gs[gi].rows; const int64_t nt = std::min<int64_t>(rem, rows / 2);
        const size_t bx = ((size_t) rows * T + 4095) & ~(size_t) 4095, bo = ((size_t) rows * T * 4 + 4095) & ~(size_t) 4095;
        g6_buf * in = grow(s.tin, 0x1000 + bx * P), * out = grow(s.tout, bo * Q * P);
        uint32_t * cb = (uint32_t *) in->host; cb[0] = Q; cb[1] = P; cb[2] = (uint32_t) p->tws; cb[3] = (uint32_t) bx; cb[4] = (uint32_t) bo;
        m.assign((size_t) nt * P, 0.0f);
        for (int pi = 0; pi < P; ++pi) {
            int8_t * blk = (int8_t *) in->host + 0x1000 + (size_t) pi * bx; const int c0 = pi * T, nc = std::min(T, K - c0);
            for (int64_t t = 0; t < nt; ++t) {
                const float * xr0 = (const float *) ((const char *) X + (t0 + t) * xs_) + c0;
                if (nc < T) { memcpy(xr.data(), xr0, nc * 4); std::fill(xr.begin() + nc, xr.end(), 0.0f); xr0 = xr.data(); }
                hilo_row(xr0, T, blk + (2 * t) * T, blk + (2 * t + 1) * T, &m[(size_t) t * P + pi]);
            }
        }
        g6_flush(in);
        void * rq = g6_submit(s.dev, gs[gi].g, &in, 1, &out, 1); GGML_ASSERT(rq); s.n_calls++;
        GGML_ASSERT(g6_wait(rq) == 0); g6_invalidate(out);
        for (int64_t t = 0; t < nt; ++t) {
            float * y = (float *) ((char *) Y + (t0 + t) * ys);
            for (int qi = 0; qi < Q; ++qi) {
                const int n0 = qi * T, nn = std::min(T, N - n0); float * yq = y + n0;
                for (int j = 0; j < nn; ++j) yq[j] = 0.0f;
                for (int pi = 0; pi < P; ++pi) {
                    const float * o = (const float *) ((const char *) out->host + (size_t) (qi * P + pi) * bo); const float mm = m[(size_t) t * P + pi];
                    const float * a = o + (2 * t) * T, * b = a + T;
                    for (int j = 0; j < nn; ++j) yq[j] += mm * (a[j] + b[j] * (1.f / 128.f));
                }
            }
        }
        t0 += nt;
    }
}
// CPU cache maintenance by address for NPU-shared buffers (EL0 may issue dc cvac / dc civac: SCTLR_EL1.UCI). The buffer-wide
// dma-buf sync walks the whole buffer: 0.33 ms for a 33 MB output and 0.04 ms for a 2 MB input, on every call.
void cache_clean(const void * p, size_t n) {                 // CPU writes -> visible to the NPU
    uintptr_t a = (uintptr_t) p & ~(uintptr_t) 63, e = (uintptr_t) p + n;
    for (; a < e; a += 64) __asm__ volatile("dc cvac, %0" :: "r"(a) : "memory");
}
void cache_inval(const void * p, size_t n) {                 // drop CPU lines before reading NPU writes (CPU never writes these)
    uintptr_t a = (uintptr_t) p & ~(uintptr_t) 63, e = (uintptr_t) p + n;
    for (; a < e; a += 64) __asm__ volatile("dc civac, %0" :: "r"(a) : "memory");
}
inline void cache_dsb() { __asm__ volatile("dsb sy" ::: "memory"); }
// int4 tiles: per bucket call, x blocks [M][TK] f32 (rotated) after a 4 KB control block, a zero block, Q output blocks + 2
// ping-pong blocks; the NPU accumulates the P slices (y = FC + acc), the CPU only copies the Q blocks out.
// The zero block sits at the end of the x buffer, sized for the largest bucket, and is zeroed once per allocation. Only the
// control block and the x rows written are cleaned, and only the output rows read are invalidated (G6NPU_T4_SYNC=1: whole
// buffer dma-buf sync, the old path).
// command-list record (kernels/tile4_cmd: tile4_cmd.s + ops_v.c): at in0 + 0x40 + 0x40 * i, u32 count at in0 + 0
struct crec { uint32_t Q, P, ws, xsel, xoff, xs, asel, aoff, aqs, ooff, os, ppoff, pps, a13, a14, type; };
void fc_compute_tiled4(packed_fc * p, const float * X, size_t xs_, int64_t M, float * Y, size_t ys) {
    state & s = S(); constexpr int T = 1024; const int TK = p->tk, K = p->K, N = p->N, Q = p->Q, P = p->P; const auto & gs = p->graphs[0];
    static const bool full_sync = getenv("G6NPU_T4_SYNC") && atoi(getenv("G6NPU_T4_SYNC")) == 1;
    int mmax = 0; for (const auto & g : gs) mmax = std::max(mmax, g.rows / 2);
    const size_t zb = ((size_t) mmax * T * 4 + 4095) & ~(size_t) 4095;
    for (int64_t t0 = 0; t0 < M;) {
        const double h0 = now_ms();
        const int64_t rem = M - t0; int gi = -1, gmax = 0;
        for (size_t i = 0; i < gs.size(); ++i) {
            if (gs[i].rows > gs[gmax].rows) gmax = (int) i;
            if (gs[i].rows >= rem * 2 && (gi < 0 || gs[i].rows < gs[gi].rows)) gi = (int) i;
        }
        if (gi < 0) gi = gmax;
        const int Mb = gs[gi].rows / 2; const int64_t nt = std::min<int64_t>(rem, Mb);
        const size_t bx = ((size_t) Mb * TK * 4 + 4095) & ~(size_t) 4095, bo = ((size_t) Mb * T * 4 + 4095) & ~(size_t) 4095;
        const bool realloc0 = !s.t4in0 || s.t4in0->size < 0x1000 + bx * P + zb || s.t4zb < zb;
        if (s.t4prep && (realloc0 || !s.t4in1 || s.t4in1->size < bo || !s.t4out || s.t4out->size < bo * (Q + 2))) {
            g6_discard(s.t4prep); s.t4prep = nullptr;                   // never let a prepared request outlive its buffers
        }
        if (realloc0) {
            if (s.t4in0) g6_buf_free(s.t4in0);
            s.t4in0 = g6_alloc(s.dev, 0x1000 + bx * P + zb); GGML_ASSERT(s.t4in0 && "g6npu: tile scratch");
            char * z = (char *) s.t4in0->host + s.t4in0->size - zb; memset(z, 0, zb); cache_clean(z, zb); s.t4zb = zb;
        }
        g6_buf * in0 = s.t4in0, * in1 = grow(s.t4in1, bo), * out = grow(s.t4out, bo * (Q + 2));
        const size_t zoff = in0->size - zb;
        uint32_t * cb = (uint32_t *) in0->host;
        if (p->cmd) {                                                   // command-list program: NOP(ws = base offset) + one grid
            crec * r = (crec *) ((char *) cb + 0x40); memset(cb, 0, 0x40 + 2 * sizeof(crec)); cb[0] = 2;
            r[0] = crec{ 1, 1, (uint32_t) p->base, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3 };
            r[1] = crec{ (uint32_t) Q, (uint32_t) P, (uint32_t) p->tws, 0, 0x1000, (uint32_t) bx, 0, (uint32_t) zoff, 0, 0, (uint32_t) bo, (uint32_t) (bo * Q), (uint32_t) bo, 0, 0, 0 };
            cache_clean(cb, 0x40 + 2 * sizeof(crec));
        } else {
            cb[0] = Q; cb[1] = P; cb[2] = (uint32_t) p->tws; cb[3] = (uint32_t) bx; cb[4] = (uint32_t) bo;
            cb[5] = (uint32_t) zoff; cb[6] = (uint32_t) (bo * Q); cache_clean(cb, 32);
        }
        // The tile programs take float activations and compute in fp16: a row with a huge entry (the "massive activation" tokens of
        // Qwen-family models reach 1e4+ in the residual stream and more at the FFN down input) overflows to inf and the NaN spreads to
        // every later token through attention. The FC is linear (y = W x, no bias), so such a row is scaled down here and its output
        // scaled back up after the call; rows within G6NPU_T4_XMAX (default 1024) are untouched.
        // The scale is a power of two (exact in floating point: a row that never overflowed gives the same result) and the limit is
        // on the INPUT, but the overflow happens in the program's accumulation before the int4 row scale (measured, Qwen3-VL-8B
        // layer 6 down: inputs scaled to max 1024 still gave inf, 128 and 16 did not), so any row whose output is still not finite
        // is re-run with 256x more headroom (up to 3 times).
        static const float xmax = getenv("G6NPU_T4_XMAX") ? (float) atof(getenv("G6NPU_T4_XMAX")) : 1024.0f;
        float xs_t[256]; GGML_ASSERT(nt <= 256);
        for (int64_t t = 0; t < nt; ++t) {
            const float * xr = (const float *) ((const char *) X + (t0 + t) * xs_); float mx = 0;
            for (int k = 0; k < K; ++k) mx = std::max(mx, std::fabs(xr[k]));
            xs_t[t] = mx > xmax ? exp2f(ceilf(log2f(mx / xmax))) : 1.0f; if (xs_t[t] != 1.0f) s.t4_scaled++;
        }
        double h1 = 0, h2 = 0;
        for (int attempt = 0; ; ++attempt) {
        for (int pi = 0; pi < P; ++pi) {
            const int c0 = pi * TK, nc = std::min(TK, K - c0); float * blk = (float *) ((char *) in0->host + 0x1000 + (size_t) pi * bx);
            for (int64_t t = 0; t < nt; ++t) {
                float * d = blk + (size_t) t * TK; rot_slice((const float *) ((const char *) X + (t0 + t) * xs_) + c0, nc, TK, d);
                if (xs_t[t] != 1.0f) { const float r = 1.0f / xs_t[t]; for (int i = 0; i < TK; ++i) d[i] *= r; }
            }
            cache_clean(blk, (size_t) nt * TK * 4);
        }
        if (full_sync) g6_flush(in0);
        cache_dsb();
        g6_buf * ins[2] = { in0, in1 };
        h1 = now_ms();
        // requests are single-use: the one for this call may have been built while the NPU ran the previous call (prepare-ahead
        // along the graph sequence seen so far; decode repeats it every token). Opt-in, G6NPU_PREP=1: 7120 of 7125 decode requests
        // prepared ahead, same text, but no gain above run-to-run noise on Llama-3.2-3B (12-10: 78-91 ms/token either way).
        static const bool prep = getenv("G6NPU_PREP") && atoi(getenv("G6NPU_PREP")) != 0;
        void * const g = gs[gi].g; void * rq = nullptr;
        if (s.t4prep) {
            if (s.t4prep_g == g && s.t4prep_b[0] == in0 && s.t4prep_b[1] == in1 && s.t4prep_b[2] == out) { rq = s.t4prep; s.t4prep_hit++; }
            else { g6_discard(s.t4prep); s.t4prep_miss++; }
            s.t4prep = nullptr;
        }
        if (rq) { GGML_ASSERT(g6_start(s.dev, rq) == 0); }            // braces: GGML_ASSERT is a bare if (a dangling else bound to it)
        else { rq = g6_submit(s.dev, g, ins, 2, &out, 1); GGML_ASSERT(rq); }
        s.n_calls++;
        if (prep) {
            if (s.t4last) s.t4succ[s.t4last] = g;
            s.t4last = g;
            auto it = s.t4succ.find(g);
            if (it != s.t4succ.end()) {
                s.t4prep = g6_prepare(s.dev, it->second, ins, 2, &out, 1); s.t4prep_g = it->second;
                s.t4prep_b[0] = in0; s.t4prep_b[1] = in1; s.t4prep_b[2] = out;
            }
        }
        GGML_ASSERT(g6_wait(rq) == 0);
        h2 = now_ms();
        if (full_sync) g6_invalidate(out);
        else { for (int qi = 0; qi < Q; ++qi) cache_inval((const char *) out->host + (size_t) qi * bo, (size_t) nt * T * 4); cache_dsb(); }
        for (int64_t t = 0; t < nt; ++t) {
            float * y = (float *) ((char *) Y + (t0 + t) * ys);
            for (int qi = 0; qi < Q; ++qi) { const int n0 = qi * T, nn = std::min(T, N - n0);
                const float * o = (const float *) ((const char *) out->host + (size_t) qi * bo) + (size_t) t * T;
                if (xs_t[t] == 1.0f) memcpy(y + n0, o, (size_t) nn * 4); else for (int j = 0; j < nn; ++j) y[n0 + j] = o[j] * xs_t[t]; }
        }
        bool redo = false;                                  // fp16 overflow left in a row: more headroom for that row, run again
        for (int64_t t = 0; t < nt; ++t) {
            const float * y = (const float *) ((const char *) Y + (t0 + t) * ys); bool bad = false;
            for (int j = 0; j < N && !bad; ++j) bad = !std::isfinite(y[j]);
            if (bad && attempt < 3) { xs_t[t] *= 256.0f; redo = true; s.t4_redo++; }
        }
        if (!redo) break;
        }
        const double h3 = now_ms(); const int b = M > 1; s.t4[b][0] += h1 - h0; s.t4[b][1] += h2 - h1; s.t4[b][2] += h3 - h2; s.t4n[b]++;
        t0 += nt;
    }
}
void fc_compute(packed_fc * p, const float * X, size_t xs, int64_t M, float * Y, size_t ys) {
    if (p->tiled && p->bits == 4) { fc_compute_tiled4(p, X, xs, M, Y, ys); return; }
    if (p->tiled) { fc_compute_tiled(p, X, xs, M, Y, ys); return; }
    state & s = S(); const int K = p->K, N = p->N;
    for (int64_t t0 = 0; t0 < M;) {
        const int64_t rem = M - t0;
        // smallest bucket that holds all remaining tokens (2 rows each), else the largest (loop)
        const auto & gs0 = p->graphs[0]; int gi = -1, gmax = 0;
        for (size_t i = 0; i < gs0.size(); ++i) {
            if (gs0[i].rows > gs0[gmax].rows) gmax = (int) i;
            if (gs0[i].rows >= rem * 2 && (gi < 0 || gs0[i].rows < gs0[gi].rows)) gi = (int) i;
        }
        if (gi < 0) gi = gmax;
        const int rows = gs0[gi].rows; const int64_t nt = std::min<int64_t>(rem, rows / 2);
        static thread_local std::vector<float> m; m.resize(nt); static thread_local std::vector<void *> reqs; reqs.resize(p->slices);
        int8_t * in0 = nullptr;
        for (int sl = 0; sl < p->slices; ++sl) {
            fc_graph & g = p->graphs[sl][gi]; int8_t * in = (int8_t *) g.in->host;
            if (sl == 0) {
                for (int64_t t = 0; t < nt; ++t) hilo_row((const float *) ((const char *) X + (t0 + t) * xs), K, in + (2 * t) * K, in + (2 * t + 1) * K, &m[t]);
                in0 = in;
            } else memcpy(in, in0, (size_t) rows * K);
            g6_flush(g.in);
            reqs[sl] = g6_submit(s.dev, g.g, &g.in, 1, &g.out, 1); GGML_ASSERT(reqs[sl]); s.n_calls++;
        }
        for (int sl = 0; sl < p->slices; ++sl) {
            fc_graph & g = p->graphs[sl][gi]; GGML_ASSERT(g6_wait(reqs[sl]) == 0); g6_invalidate(g.out);
            const float * o = (const float *) g.out->host; const int nt_ = p->nt;
            for (int64_t t = 0; t < nt; ++t) {
                float * y = (float *) ((char *) Y + (t0 + t) * ys) + (size_t) sl * nt_; const float * a = o + (2 * t) * nt_, * b = a + nt_; const float mm = m[t];
                for (int n = 0; n < nt_; ++n) y[n] = mm * (a[n] + b[n] * (1.f / 128.f));
            }
        }
        t0 += nt;
    }
    GGML_UNUSED(N);
}
// group membership by tensor name: blk.L.attn_{q,k,v}.weight → "L.attn"; blk.L.ffn_{gate,up}.weight (dense) → "L.ffn"
bool group_of(const ggml_tensor * w, std::string & key, int & idx) {
    int L; char role[64];
    if (sscanf(w->name, "blk.%d.%63[^.].weight", &L, role) != 2) return false;
    static const char * attn[] = {"attn_q", "attn_k", "attn_v"}, * ffn[] = {"ffn_gate", "ffn_up"};
    for (int i = 0; i < 3; ++i) if (!strcmp(role, attn[i])) { key = std::to_string(L) + ".attn"; idx = i; return true; }
    for (int i = 0; i < 2; ++i) if (!strcmp(role, ffn[i])) { key = std::to_string(L) + ".ffn"; idx = i; return true; }
    return false;
}
// Record w in its q|k|v or gate|up group. Called from supports_op too: the scheduler asks about every node before any graph
// runs, and Llama's q sits in a different split than k/v (RoPE on q runs on the CPU in between), so the graph pre-scan alone
// saw an incomplete group at q's first call and packed q by itself (later freed).
void note_group_member(const ggml_tensor * w) {
    static const bool off = getenv("G6NPU_NOGROUP") != nullptr; std::string key; int idx;
    if (off || !w || !w->data || !group_of(w, key, idx)) return;       // (no data: llama.cpp only estimates memory with a model that is not loaded)
    auto & g = S().groups[key]; const int nmem = key.find(".attn") != std::string::npos ? 3 : 2;
    if ((int) g.w.size() < nmem) { g.w.resize(nmem, nullptr); g.d.resize(nmem, nullptr); }
    if (!g.w[idx]) { g.w[idx] = w; g.d[idx] = w->data; watch(w); }
}
// A group member computed alone before the group was complete (its siblings sat in another split) keeps a packed copy that
// the group makes redundant once the group serves every batch size the single would: free it (graphs, buffers, cache entry).
void free_single_if_covered(const packed_fc * grp, const ggml_tensor * w) {
    state & s = S(); auto it = s.fc_cache.find(w->data); if (it == s.fc_cache.end()) return;
    int gmax = 0; for (auto & gg : grp->graphs[0]) gmax = std::max(gmax, gg.rows);
    const int mrows = find_fc((int) w->ne[1], (int) w->ne[0], 128) || !s.tiles.empty() || !s.tiles4.empty() ? 128 : 16;
    if (gmax < mrows) return;                                      // the single still serves large batches
    packed_fc * p = it->second;
    if (s.t4prep) { g6_discard(s.t4prep); s.t4prep = nullptr; }      // prepared request / graph sequence may name a graph unbound here
    s.t4succ.clear(); s.t4last = nullptr;
    for (auto & sl : p->graphs) for (auto & gg : sl) { g6_unbind(s.dev, gg.g); if (gg.in) g6_buf_free(gg.in); if (gg.out) g6_buf_free(gg.out); }
    for (g6_buf * b : p->p1) g6_buf_free(b);
    s.fc_cache.erase(it); G6LOG("freed the single copy of %s (group covers it)\n", w->name); delete p;
}
// G6NPU_ONESHOT=1: free a packed weight right after its last use in a graph that runs once (a prompt encoder's single
// forward pass): its NPU copy and graphs go away, so the model's NPU footprint is ~one layer instead of all weights and another
// NPU job (image blocks) can register at the same time. A later use repacks (from the disk cache when it is on).
bool oneshot() { static const bool o = getenv("G6NPU_ONESHOT") && atoi(getenv("G6NPU_ONESHOT")) != 0; return o; }
void free_packed(packed_fc * p) {
    state & s = S();
    if (s.t4prep) { g6_discard(s.t4prep); s.t4prep = nullptr; }      // a prepared request may name a graph unbound here
    s.t4succ.clear(); s.t4last = nullptr;
    for (auto & sl : p->graphs) for (auto & gg : sl) { g6_unbind(s.dev, gg.g); if (gg.in) g6_buf_free(gg.in); if (gg.out) g6_buf_free(gg.out); }
    for (g6_buf * b : p->p1) g6_buf_free(b);
    delete p;
}
void run_mul_mat(ggml_tensor * dst) {
    state & s = S(); const ggml_tensor * w = dst->src[0], * x = dst->src[1]; const int64_t M = ggml_nrows(x);
    std::string key; int idx = -1;
    if (!getenv("G6NPU_NOGROUP") && group_of(w, key, idx)) {
        auto & g = s.groups[key]; const int nmem = key.find(".attn") != std::string::npos ? 3 : 2;
        if ((int) g.w.size() < nmem) { g.w.resize(nmem, nullptr); g.d.resize(nmem, nullptr); }
        g.w[idx] = w; g.d[idx] = w->data;
        bool all = true; for (auto * t : g.w) all = all && t;
        if (all && !g.p && !g.tried) {
            g.tried = true; g.p = pack_fc_multi(g.w);
            if (g.p) { g.of = g.d; g.off.assign(nmem, 0); g.ntot = 0; for (int i = 0; i < nmem; ++i) { g.off[i] = g.ntot; g.ntot += (int) g.w[i]->ne[1]; } }
            if (g.p) for (const ggml_tensor * m : g.w) free_single_if_covered(g.p, m);   // a member packed before its group completed
        }
        // group if its largest bucket is not smaller than the member's own (else large prefill batches loop more)
        auto max_rows = [](const packed_fc * q) { int r = 0; for (auto & gg : q->graphs[0]) r = std::max(r, gg.rows); return r; };
        const int mrows = find_fc((int) w->ne[1], (int) w->ne[0], 128) ? 128 : 16;
        // (two models loaded at once share the layer names: the copy serves only the weights it was made from)
        if (g.p && g.of[idx] == w->data && ggml_is_contiguous(x) && (max_rows(g.p) >= mrows || 2 * M <= max_rows(g.p))) {
            const size_t xb = (size_t) M * x->ne[0] * sizeof(float); const int n = (int) w->ne[1];
            const bool hit = g.M == M && !(g.served & (1u << idx)) && g.x.size() * sizeof(float) == xb && !memcmp(g.x.data(), x->data, xb);
            if (!hit) {                                                                        // run the fused call for all members
                g.x.assign((const float *) x->data, (const float *) x->data + (size_t) M * x->ne[0]); g.M = M; g.served = 0;
                g.y.resize((size_t) M * g.ntot);
                fc_compute(g.p, (const float *) x->data, x->nb[1], M, g.y.data(), (size_t) g.ntot * sizeof(float));
            }
            for (int64_t t = 0; t < M; ++t) memcpy((char *) dst->data + t * dst->nb[1], g.y.data() + (size_t) t * g.ntot + g.off[idx], n * sizeof(float));
            g.served |= 1u << idx;
            if (oneshot() && !g.p->cmd && g.served == (1u << nmem) - 1) {    // every member served: drop the group's NPU copy (a chain keeps its own)
                free_packed(g.p); g.p = nullptr; std::vector<float>().swap(g.x); std::vector<float>().swap(g.y); g.M = 0;
            }
            return;
        }
    }
    packed_fc * p = pack_fc(w); GGML_ASSERT(p && "g6npu: weight not packable");
    fc_compute(p, (const float *) x->data, x->nb[1], M, (float *) dst->data, dst->nb[1]);
    if (oneshot() && !p->cmd) { auto it = s.fc_cache.find(w->data); if (it != s.fc_cache.end() && it->second == p) { s.fc_cache.erase(it); free_packed(p); } }
}

// ---------------------------------------------------------------- MoE (fused rotated expert program)
bool is_exps(const ggml_tensor * w, const char * kind) { return w && strstr(w->name, kind) && strstr(w->name, "_exps"); }
packed_moe * pack_moe(const ggml_tensor * gate, const ggml_tensor * up, const ggml_tensor * down) {
    state & s = S(); auto it = s.moe_cache.find(down->data); if (it != s.moe_cache.end()) return it->second;
    watch(gate); watch(up); watch(down);
    double a = now_ms(); auto * p = new packed_moe; const int E = (int) down->ne[2]; const size_t sz = g6_rotmap_p1_size(s.ex.rmap);
    if (s.ex_loop) { GGML_ASSERT(sz == 0x553000 && "looped program stride"); p->all = g6_alloc(s.dev, sz * E); GGML_ASSERT(p->all); }
    for (int e = 0; e < E; ++e) {
        g6_buf * b = p->all ? nullptr : g6_alloc(s.dev, sz); void * dst = p->all ? (char *) p->all->host + (size_t) e * sz : b->host;
        if (g6_pack_rot_expert_q40(dst, s.ex.rmap, (const char *) gate->data + e * gate->nb[2], (const char *) up->data + e * up->nb[2], (const char *) down->data + e * down->nb[2])) {
            GGML_ABORT("g6npu: %s expert %d is not per-channel Q4_0 (block scales differ within a row) — use the rotated per-channel export", down->name, e);
        }
        if (b) { g6_flush(b); p->p1.push_back(b); }
    }
    if (p->all) g6_flush(p->all);
    if (!s.ex_graph) {
        s.ex_graph = p->all ? g6_bind_buf(s.dev, s.ex.loop, p->all) : g6_bind_buf(s.dev, s.ex.prog, p->p1[0]); GGML_ASSERT(s.ex_graph);
        const size_t ni = p->all ? s.loop_n * LOOP_XS : g6_in_size(s.ex_graph, 0), no = p->all ? s.loop_n * LOOP_OS : g6_out_size(s.ex_graph, 0);
        if (p->all) GGML_ASSERT(g6_in_size(s.ex_graph, 0) == LOOP_OS && g6_out_size(s.ex_graph, 0) == LOOP_OS && s.ex.M == 16);
        for (int i = 0; i < 8; ++i) { s.ex_in.push_back(g6_alloc(s.dev, ni)); s.ex_out.push_back(g6_alloc(s.dev, no)); }
        if (p->all) for (int i = 0; i < 4; ++i) { s.ex_in1.push_back(g6_alloc(s.dev, LOOP_XS)); s.ex_out1.push_back(g6_alloc(s.dev, LOOP_OS + LOOP_MAXN * LOOP_ROW)); }
    }
    if (p->all && g6_transport(s.dev)) {                             // Tachyon: this layer's container now, then drop our copy
        GGML_ASSERT(g6_set_param(s.ex_graph, 1, p->all) == 0 && g6_release_host(s.dev, p->all) == 0 && "g6npu: expert container");
    }
    release_src(gate); release_src(up); release_src(down);
    s.t_pack += now_ms() - a; s.moe_cache[down->data] = p; G6LOG("packed %s: %d experts in %.0f ms\n", down->name, E, now_ms() - a);
    return p;
}
void fwht_rot(const float * x, const int8_t * d1, float * v) {        // R1 x = H2048 (d1 ⊙ x) / sqrt(2048)
    const int D = 2048; for (int i = 0; i < D; ++i) v[i] = x[i] * d1[i];
    fwht(v, nullptr, 1.0f / std::sqrt((float) D), v);
}
void run_moe(ggml_tensor * dst) {
    state & s = S(); const ggml_tensor * down = dst->src[0], * glu = dst->src[1], * ids = dst->src[2];
    const ggml_tensor * gmm = glu->src[0], * umm = glu->src[1];
    const ggml_tensor * gate = gmm->src[0], * up = umm->src[0], * xin = gmm->src[1];
    packed_moe * p = pack_moe(gate, up, down);
    const int D = (int) xin->ne[0], n_used = (int) ids->ne[0], T = (int) ids->ne[1], Mx = s.ex.M, E = (int) down->ne[2];
    GGML_ASSERT(D == 2048 && dst->ne[0] == 2048);
    std::vector<float> xr((size_t) T * D);
    const int8_t * d1 = g6_rotmap_d1(s.ex.rmap);
    for (int t = 0; t < T; ++t) fwht_rot((const float *) ((const char *) xin->data + t * xin->nb[2]), d1, xr.data() + (size_t) t * D);
    std::vector<std::vector<std::pair<int, int>>> by_e(E);              // expert → (token, slot)
    for (int t = 0; t < T; ++t) for (int j = 0; j < n_used; ++j) {
        int e = *(const int32_t *) ((const char *) ids->data + t * ids->nb[1] + j * ids->nb[0]); if (e >= 0 && e < E) by_e[e].push_back({t, j});
    }
    struct dst_row { int t, j; size_t off; };                            // dst (token, slot) ← output bytes at off
    struct job { void * req; int slot; std::vector<dst_row> rows; };
    std::vector<job> ring; int next = 0;
    std::vector<g6_buf *> & rin = (p->all && T == 1) ? s.ex_in1 : s.ex_in, & rout = (p->all && T == 1) ? s.ex_out1 : s.ex_out;
    const int NS = (int) rin.size();
    const int bt = T > 1;
    auto finish = [&](job & jb) {
        const double w0 = now_ms(); GGML_ASSERT(g6_wait(jb.req) == 0); s.t_wait[bt] += now_ms() - w0; g6_invalidate(rout[jb.slot]); const char * o = (const char *) rout[jb.slot]->host;
        for (const dst_row & r : jb.rows) memcpy((char *) dst->data + r.t * dst->nb[2] + r.j * dst->nb[1], o + r.off, D * sizeof(float));
    };
    auto take_slot = [&]() { if ((int) ring.size() == NS) { finish(ring.front()); ring.erase(ring.begin()); } const int sl = next; next = (next + 1) % NS; return sl; };
    auto submit = [&](job && jb) {
        g6_flush(rin[jb.slot]); jb.req = g6_submit(s.dev, s.ex_graph, &rin[jb.slot], 1, &rout[jb.slot], 1); GGML_ASSERT(jb.req); s.n_calls++;
        ring.push_back(std::move(jb));
    };
    if (p->all) {                                                       // looped program: one weight buffer per layer
        GGML_ASSERT(g6_set_param(s.ex_graph, 1, p->all) == 0);
        if (T == 1) {                                                   // decode: the token's experts in one call
            int32_t ex[LOOP_MAXN]; int n = 0; job jb{nullptr, 0, {}};
            for (int j = 0; j < n_used && n < LOOP_MAXN; ++j) {
                const int e = *(const int32_t *) ((const char *) ids->data + j * ids->nb[0]); if (e < 0 || e >= E) continue;
                ex[n] = e; jb.rows.push_back({0, j, (size_t) n * LOOP_ROW}); ++n;
            }
            GGML_ASSERT(n_used <= LOOP_MAXN);
            if (n) {
                jb.slot = take_slot(); char * in = (char *) rin[jb.slot]->host;
                memcpy(in, xr.data(), D * sizeof(float)); loop_ctl(in, ex, n, 0, LOOP_ROW); submit(std::move(jb));
            }
        } else {                                                        // batch: up to loop_n (expert, ≤16 tokens) chunks per call
            job jb{nullptr, -1, {}}; int32_t ex[LOOP_MAXN]; int n = 0;
            auto flush_job = [&]() { if (!n) return; loop_ctl(rin[jb.slot]->host, ex, n, (uint32_t) LOOP_XS, (uint32_t) LOOP_OS); submit(std::move(jb)); jb = job{nullptr, -1, {}}; n = 0; };
            for (int e = 0; e < E; ++e) for (size_t c = 0; c < by_e[e].size(); c += Mx) {
                if (n == 0) jb.slot = take_slot();
                float * xb = (float *) ((char *) rin[jb.slot]->host + n * LOOP_XS); const size_t cnt = std::min<size_t>(Mx, by_e[e].size() - c);
                for (size_t r = 0; r < cnt; ++r) {
                    const auto & tj = by_e[e][c + r]; memcpy(xb + r * D, xr.data() + (size_t) tj.first * D, D * sizeof(float));
                    jb.rows.push_back({tj.first, tj.second, n * LOOP_OS + r * D * sizeof(float)});
                }
                ex[n++] = e;                                            // rows cnt..15 of the block keep stale data, never read
                if (n == s.loop_n) flush_job();
            }
            flush_job();
        }
        for (auto & jb : ring) finish(jb);
        return;
    }
    for (int e = 0; e < E; ++e) for (size_t c = 0; c < by_e[e].size(); c += Mx) {
        const int slot = take_slot(); float * in = (float *) rin[slot]->host;
        job jb{nullptr, slot, {}}; const size_t n = std::min<size_t>(Mx, by_e[e].size() - c);
        for (size_t r = 0; r < n; ++r) { jb.rows.push_back({by_e[e][c + r].first, by_e[e][c + r].second, r * D * sizeof(float)}); memcpy(in + r * D, xr.data() + (size_t) by_e[e][c + r].first * D, D * sizeof(float)); }
        // rows n..Mx-1 keep stale data: their outputs are never read
        GGML_ASSERT(g6_set_param(s.ex_graph, 1, p->p1[e]) == 0);
        submit(std::move(jb));
    }
    for (auto & jb : ring) finish(jb);
}

// ---------------------------------------------------------------- op support
bool is_weight(const ggml_tensor * t) { return t && t->buffer && ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS; }
bool supports_mul_mat(const ggml_tensor * op) {
    const ggml_tensor * w = op->src[0], * x = op->src[1];
    if (!is_weight(w) || w->ne[2] != 1 || w->ne[3] != 1 || !ggml_is_contiguous(w)) return false;
    if (x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || op->type != GGML_TYPE_F32) return false;
    if (w->type != GGML_TYPE_F32 && !ggml_get_type_traits(w->type)->to_float) return false;
    return fc_supported((int) w->ne[1], (int) w->ne[0]);
}
bool moe_expert_ok(const ggml_tensor * mm) {
    return mm && mm->op == GGML_OP_MUL_MAT_ID && mm->src[0] && mm->src[0]->type == GGML_TYPE_Q4_0 && is_weight(mm->src[0]);
}
bool supports_moe_node(const ggml_tensor * op) {
    if (!S().experts) return false;
    if (op->op == GGML_OP_MUL_MAT_ID) {
        const ggml_tensor * w = op->src[0]; if (!moe_expert_ok(op)) return false;
        if (is_exps(w, "ffn_gate") || is_exps(w, "ffn_up")) return w->ne[0] == 2048 && w->ne[1] == 1792 && op->src[1]->type == GGML_TYPE_F32;
        if (is_exps(w, "ffn_down")) {
            const ggml_tensor * g = op->src[1];
            return w->ne[0] == 1792 && w->ne[1] == 2048 && g && g->op == GGML_OP_GLU && ggml_get_glu_op(g) == GGML_GLU_OP_SWIGLU &&
                   moe_expert_ok(g->src[0]) && moe_expert_ok(g->src[1]) && is_exps(g->src[0]->src[0], "ffn_gate") && is_exps(g->src[1]->src[0], "ffn_up");
        }
        return false;
    }
    if (op->op == GGML_OP_GLU) {
        return ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU && op->src[1] && moe_expert_ok(op->src[0]) && moe_expert_ok(op->src[1]) &&
               is_exps(op->src[0]->src[0], "ffn_gate") && is_exps(op->src[1]->src[0], "ffn_up");
    }
    return false;
}

#include "ggml-g6npu-attn.inc"

// ---------------------------------------------------------------- chained decode: glue ops + one command list per layer
// One-token glue the scheduler places here when chaining is on (hidden = chain_width()): ADD (residual), RMS_NORM, MUL by a *_norm weight,
// dense SWIGLU. Inside a chain they run on the NPU control core; anywhere else they run here on the CPU (glue_cpu).
bool glue_ok(const ggml_tensor * op) {
    if (!chain_enabled() || op->type != GGML_TYPE_F32 || ggml_nrows(op) != 1 || !ggml_is_contiguous(op) || op->ne[0] % 1024) return false;
    const ggml_tensor * a = op->src[0], * b = op->src[1];
    if (!a || a->type != GGML_TYPE_F32 || !ggml_is_contiguous(a)) return false;
    const int64_t D = chain_width(); if (!D) return false;
    switch (op->op) {
        case GGML_OP_ADD: return op->ne[0] == D && b && b->type == GGML_TYPE_F32 && ggml_is_contiguous(b) && ggml_are_same_shape(a, b) && ggml_are_same_shape(a, op);
        case GGML_OP_RMS_NORM: return op->ne[0] == D && ggml_are_same_shape(a, op);
        case GGML_OP_MUL: return op->ne[0] == D && b && is_weight(b) && b->type == GGML_TYPE_F32 && ggml_nelements(b) == op->ne[0] && strstr(b->name, "_norm") && ggml_are_same_shape(a, op);
        case GGML_OP_GET_ROWS: return op->ne[0] == D && b && b->type == GGML_TYPE_I32 && ggml_nelements(b) == 1;   // last layer's output-row pick
        case GGML_OP_GLU: return ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU && b && a->op == GGML_OP_MUL_MAT && b->op == GGML_OP_MUL_MAT &&
                                 b->type == GGML_TYPE_F32 && ggml_is_contiguous(b) && ggml_are_same_shape(a, b) && ggml_are_same_shape(a, op);
        default: return false;
    }
}
float op_eps(const ggml_tensor * rms) { float e; memcpy(&e, rms->op_params, sizeof e); return e; }
void glue_cpu(ggml_tensor * op) {
    on_cpu(op);
    const int64_t n = ggml_nelements(op); float * y = (float *) op->data; const float * a = (const float *) op->src[0]->data;
    switch (op->op) {
        case GGML_OP_ADD: { const float * b = (const float *) op->src[1]->data; for (int64_t i = 0; i < n; ++i) y[i] = a[i] + b[i]; } break;
        case GGML_OP_RMS_NORM: { double ss = 0; for (int64_t i = 0; i < n; ++i) ss += (double) a[i] * a[i];
            const float k = 1.0f / sqrtf((float) (ss / n) + op_eps(op)); for (int64_t i = 0; i < n; ++i) y[i] = a[i] * k; } break;
        case GGML_OP_MUL: { const float * b = (const float *) op->src[1]->data; for (int64_t i = 0; i < n; ++i) y[i] = a[i] * b[i]; } break;
        case GGML_OP_GLU: { const float * b = (const float *) op->src[1]->data; const bool sw = ggml_get_op_params_i32(op, 1) != 0;
            const float * g = sw ? b : a, * u = sw ? a : b; for (int64_t i = 0; i < n; ++i) y[i] = g[i] / (1.0f + expf(-g[i])) * u[i]; } break;
        case GGML_OP_GET_ROWS: { const int32_t r = *(const int32_t *) op->src[1]->data; GGML_ASSERT(r >= 0 && r < op->src[0]->ne[1]);
            memcpy(y, (const char *) op->src[0]->data + (size_t) r * op->src[0]->nb[1], (size_t) n * 4); } break;
        default: GGML_ABORT("g6npu: glue_cpu %s", ggml_op_desc(op));
    }
}
bool view_op(const ggml_tensor * t) { return t->op == GGML_OP_NONE || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE; }
// Decode, one token: node i is o_c's MUL_MAT. Match (by dataflow, gate/up in either order) the rest of the chain inside this split:
// ADD(o, res) -> RMS_NORM -> MUL(ffn_norm) -> gate, up -> SWIGLU -> down -> ADD(down, ffn_inp) -> RMS_NORM -> MUL(attn_norm_{c+1})
// -> q_{c+1}; nothing else may compute in between. Then one NPU call: o+res, NORM_ROT, gate|up, SWIGLU_ROT, down+res, NORM_ROT, q|k|v.
// Written back: both residuals, the c+1 norm output (CPU, from the residual) and q; k/v come from the q|k|v group cache.
bool run_chain(ggml_cgraph * cg, int i, std::vector<char> & done) {
    state & s = S(); ggml_tensor * o = cg->nodes[i]; int c;
    if (!chain_enabled() || ggml_nrows(o->src[1]) != 1 || !ggml_is_contiguous(o->src[1]) || chain_part(o->src[0], 1, c) != 0) return false;
    if (!chain_view({o->src[0]})) return false;
    const auto & ch = s.chains[c]; const ggml_tensor * const * W = ch.w;
    ggml_tensor * add1 = nullptr, * rms1 = nullptr, * mul1 = nullptr, * gate = nullptr, * up = nullptr, * glu = nullptr, * down = nullptr,
                * add2 = nullptr, * rms2 = nullptr, * mul2 = nullptr, * qn = nullptr, * res = nullptr, * gro = nullptr, * grr = nullptr;
    std::vector<int> used;
    for (int j = i + 1; j < cg->n_nodes && !qn; ++j) {
        ggml_tensor * n = cg->nodes[j]; if ((n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || view_op(n)) continue;
        bool ok = false;
        if (!add1) {   // tail: llama.cpp picks the output rows (get_rows on o and on the residual) before the add
            if (ch.tail && n->op == GGML_OP_GET_ROWS && glue_ok(n) && !gro && n->src[0] == o) { gro = n; ok = true; }
            else if (ch.tail && n->op == GGML_OP_GET_ROWS && glue_ok(n) && !grr && n->src[0] != o) { grr = n; ok = true; }
            else if (n->op == GGML_OP_ADD) { const ggml_tensor * oo = gro ? gro : o;
                if (n->src[0] == oo || n->src[1] == oo) { add1 = n; res = n->src[0] == oo ? n->src[1] : n->src[0]; ok = !ch.tail || (gro && grr && res == grr); } }
        }
        else if (!rms1) { ok = n->op == GGML_OP_RMS_NORM && n->src[0] == add1; if (ok) rms1 = n; }
        else if (!mul1) { ok = n->op == GGML_OP_MUL && n->src[0] == rms1 && glue_ok(n); if (ok) mul1 = n; }
        else if (!gate || !up) {
            if (n->op == GGML_OP_MUL_MAT && n->src[1] == mul1) { if (n->src[0] == W[1] && !gate) { gate = n; ok = true; } else if (n->src[0] == W[2] && !up) { up = n; ok = true; } }
        }
        else if (!glu) { ok = n->op == GGML_OP_GLU && ggml_get_glu_op(n) == GGML_GLU_OP_SWIGLU && n->src[0] == gate && n->src[1] == up && ggml_get_op_params_i32(n, 1) == 0; if (ok) glu = n; }
        else if (!down) { ok = n->op == GGML_OP_MUL_MAT && n->src[0] == W[3] && n->src[1] == glu; if (ok) down = n; }
        else if (!add2) { ok = n->op == GGML_OP_ADD && ((n->src[0] == down && n->src[1] == add1) || (n->src[0] == add1 && n->src[1] == down)); if (ok) add2 = n; }
        else if (!rms2) { ok = n->op == GGML_OP_RMS_NORM && n->src[0] == add2; if (ok) rms2 = n; }
        else if (!mul2) { ok = n->op == GGML_OP_MUL && n->src[0] == rms2 && glue_ok(n); if (ok) mul2 = n; }
        else { ok = n->op == GGML_OP_MUL_MAT && n->src[0] == W[4] && n->src[1] == mul2; if (ok) qn = n; }
        if (!ok) return false;
        used.push_back(j);
    }
    if (!qn || !glue_ok(add1) || !glue_ok(add2) || !glue_ok(rms1) || !glue_ok(rms2) || res->ne[0] != ch.D) return false;
    const ggml_tensor * res_src = res;     // tail: the row picks are identities for one token (index 0 of a one-row tensor), checked here
    if (ch.tail) {
        for (const ggml_tensor * gr : { gro, grr }) if (*(const int32_t *) gr->src[1]->data != 0 || ggml_nrows(gr->src[0]) != 1) return false;
        res_src = grr->src[0];
    }
    const double t0 = now_ms(); constexpr size_t KB = 1024; const int H = ch.H, Kd = ch.Kd, D = ch.D, TK = D, QD = D / 1024;
    // layouts (bytes; D = 3072 gives the original 3072-only layout). A grid's x rows are TK floats apart (row 0 used, rows 1..7 slack); its
    // outputs / accumulators are 1024-float row-0 blocks 4 KB apart (+ 7 rows slack).
    // in0: records | X o's input | RES | ZB zero block | G1 | G2 | SG signs
    const size_t XR = (size_t) 8 * TK * 4, AR = (size_t) (QD - 1) * 4 * KB + 32 * KB;
    const size_t X = 0x1000, RES = X + XR, ZB = RES + AR, G1 = ZB + 32 * KB, G2 = G1 + (size_t) D * 4, SG = G2 + (size_t) D * 4, IN0 = SG + 8 * KB;
    // out: R1 ffn_inp | XG rot(norm) | GU gate|up | XD rot(swiglu) | R2 l_out | XQ rot(norm) | QKV | PP partial sums
    const size_t R1 = 0, XG = R1 + AR, GU = XG + XR, XD = GU + (size_t) (ch.Qgu - 1) * 4 * KB + 32 * KB,
                 R2 = XD + (size_t) (Kd - TK) * 4 + XR, XQ = R2 + AR, QKV = XQ + XR, PP = QKV + (size_t) (ch.Qqkv - 1) * 4 * KB + 32 * KB, OUT = PP + 64 * KB;
    if (!s.ch_in0 || s.ch_in0->size < IN0 || s.ch_D != D) {
        if (s.ch_in0) g6_buf_free(s.ch_in0);
        s.ch_in0 = g6_alloc(s.dev, IN0); GGML_ASSERT(s.ch_in0); memset(s.ch_in0->host, 0, IN0); memcpy((char *) s.ch_in0->host + SG, s.d1, sizeof s.d1); g6_flush(s.ch_in0);
    }
    if (!s.ch_out || s.ch_out->size < OUT || s.ch_H != H || s.ch_D != D) {   // XD's pad [H, Kd) must be zero: only this chain buffer ever holds it
        if (s.ch_out) g6_buf_free(s.ch_out); s.ch_out = g6_alloc(s.dev, OUT); GGML_ASSERT(s.ch_out); memset(s.ch_out->host, 0, OUT); g6_flush(s.ch_out); s.ch_H = H;
    }
    s.ch_D = D;
    void * g8 = nullptr; for (const auto & gg : ch.part[0]->graphs[0]) if (gg.rows == 16) g8 = gg.g;
    if (!g8) return false;
    if (!s.ch_in1 || s.ch_in1->size < g6_in_size(g8, 1)) {
        if (s.ch_in1) g6_buf_free(s.ch_in1);
        s.ch_in1 = g6_alloc(s.dev, (g6_in_size(g8, 1) + 4095) & ~(size_t) 4095); GGML_ASSERT(s.ch_in1); g6_flush(s.ch_in1);
    }
    char * in = (char *) s.ch_in0->host; char * ob = (char *) s.ch_out->host;
    rot_slice((const float *) o->src[1]->data, D, TK, (float *) (in + X)); cache_clean(in + X, (size_t) D * 4);
    memcpy(in + RES, res_src->data, (size_t) D * 4); cache_clean(in + RES, (size_t) D * 4);
    memcpy(in + G1, mul1->src[1]->data, (size_t) D * 4); memcpy(in + G2, mul2->src[1]->data, (size_t) D * 4); cache_clean(in + G1, (size_t) 2 * D * 4);
    const float e1 = op_eps(rms1), e2 = op_eps(rms2); uint32_t e1b, e2b; memcpy(&e1b, &e1, 4); memcpy(&e2b, &e2, 4);
    const uint32_t tws = (uint32_t) ch.part[0]->tws, L4 = 4 * KB, PS = 32 * KB, XS = (uint32_t) TK * 4, Dq = (uint32_t) QD, Du = (uint32_t) D, Tu = (uint32_t) TK;
    uint32_t * cb = (uint32_t *) in; crec * r = (crec *) (in + 0x40); memset(cb, 0, 0x40 + 7 * sizeof(crec)); cb[0] = 7;
    r[0] = crec{ Dq, 1, tws, 0, (uint32_t) X, XS, 0, (uint32_t) RES, L4, (uint32_t) R1, L4, (uint32_t) PP, PS, 0, 0, 0 };                     // o + res
    r[1] = crec{ 1, 1, 0, 1, (uint32_t) R1, 0, 1, (uint32_t) XG, (uint32_t) G1, 0, Du, e1b, (uint32_t) SG, 0, Tu, 1 };                    // NORM_ROT
    r[2] = crec{ (uint32_t) ch.Qgu, 1, tws, 1, (uint32_t) XG, XS, 0, (uint32_t) ZB, 0, (uint32_t) GU, L4, (uint32_t) PP, PS, 0, 0, 0 };      // gate|up
    r[3] = crec{ 1, 1, 0, 1, (uint32_t) GU, 0, 1, (uint32_t) XD, 0, (uint32_t) Kd, (uint32_t) H, 0, (uint32_t) SG, 0, Tu, 2 };              // SWIGLU_ROT
    r[4] = crec{ Dq, (uint32_t) ch.Pd, tws, 1, (uint32_t) XD, XS, 1, (uint32_t) R1, L4, (uint32_t) R2, L4, (uint32_t) PP, PS, 0, 0, 0 };       // down + ffn_inp
    r[5] = crec{ 1, 1, 0, 1, (uint32_t) R2, 0, 1, (uint32_t) XQ, (uint32_t) G2, 0, Du, e2b, (uint32_t) SG, 0, Tu, 1 };                    // NORM_ROT
    r[6] = crec{ (uint32_t) ch.Qqkv, 1, tws, 1, (uint32_t) XQ, XS, 0, (uint32_t) ZB, 0, (uint32_t) QKV, L4, (uint32_t) PP, PS, 0, 0, 0 };    // q|k|v
    cache_clean(cb, 0x40 + 7 * sizeof(crec)); cache_dsb();
    g6_buf * ins[2] = { s.ch_in0, s.ch_in1 }; const double t1 = now_ms();
    void * rq = g6_submit(s.dev, g8, ins, 2, &s.ch_out, 1); GGML_ASSERT(rq); s.n_calls++; GGML_ASSERT(g6_wait(rq) == 0);
    const double t2 = now_ms();
    cache_inval(ob + R1, (size_t) D * 4); cache_inval(ob + R2, (size_t) D * 4); cache_inval(ob + QKV, (size_t) ch.Nqkv * 4); cache_dsb();
    memcpy(add1->data, ob + R1, (size_t) D * 4); memcpy(add2->data, ob + R2, (size_t) D * 4);
    {   // the c+1 attention norm in the natural basis (k/v read it from the group cache check; rms2's value for any other reader)
        const float * r2 = (const float *) (ob + R2); const float * g2 = (const float *) mul2->src[1]->data; double ss = 0;
        for (int k = 0; k < D; ++k) ss += (double) r2[k] * r2[k];
        const float kk = 1.0f / sqrtf((float) (ss / D) + e2); float * yr = (float *) rms2->data, * ym = (float *) mul2->data;
        for (int k = 0; k < D; ++k) { yr[k] = r2[k] * kk; ym[k] = yr[k] * g2[k]; }
    }
    if (ch.tail) memcpy(qn->data, ob + QKV, (size_t) ch.Nqkv * 4);                 // logits
    else {
        auto & g = s.groups[std::to_string(c + 1) + ".attn"];
        g.w = { W[4], W[5], W[6] }; g.d = { W[4]->data, W[5]->data, W[6]->data };
        if (!g.p) { g.tried = true; g.of = g.d; g.p = ch.part[3]; g.off = { 0, (int) W[4]->ne[1], (int) (W[4]->ne[1] + W[5]->ne[1]) }; g.ntot = ch.Nqkv; }
        if (g.of == g.d) {                                                          // else: another loaded model's layer of this name
            g.x.assign((const float *) mul2->data, (const float *) mul2->data + D); g.M = 1;
            g.y.assign((const float *) (ob + QKV), (const float *) (ob + QKV) + ch.Nqkv); g.served = 1u;
        }
        memcpy(qn->data, ob + QKV, (size_t) W[4]->ne[1] * 4);
    }
    for (int j : used) done[j] = 1;
    s.n_chain++; s.t_chain[0] += t1 - t0; s.t_chain[1] += t2 - t1; s.t_chain[2] += now_ms() - t2;
    if (ch.tail) { s.n_tail++; s.t_tail += t2 - t1; }
    return true;
}

// ---------------------------------------------------------------- unloading: the copies made from the llama.cpp buffer [a, e)
void free_chain(state::chain_t & ch) {                        // the four parts are views of one buffer and share its graphs
    state & s = S(); auto part_of = [&](const packed_fc * p) { return p && (p == ch.part[0] || p == ch.part[1] || p == ch.part[2] || p == ch.part[3]); };
    for (auto it = s.fc_cache.begin(); it != s.fc_cache.end();) it = part_of(it->second) ? s.fc_cache.erase(it) : std::next(it);
    for (auto & kv : s.groups) if (part_of(kv.second.p)) { auto g = std::move(kv.second); kv.second = state::group(); kv.second.w = g.w; kv.second.d = g.d; }
    for (auto & gg : ch.part[0]->graphs[0]) g6_unbind(s.dev, gg.g);
    for (packed_fc * p : ch.part) delete p;
    g6_buf_free(ch.buf);
}
void free_experts() {                                         // all layers: one graph serves them all, layers still in use are packed again
    state & s = S(); if (s.ex_graph) { g6_unbind(s.dev, s.ex_graph); s.ex_graph = nullptr; }
    for (auto & kv : s.moe_cache) { for (g6_buf * b : kv.second->p1) g6_buf_free(b); if (kv.second->all) g6_buf_free(kv.second->all); delete kv.second; }
    s.moe_cache.clear();
    for (auto * v : { &s.ex_in, &s.ex_out, &s.ex_in1, &s.ex_out1 }) { for (g6_buf * b : *v) g6_buf_free(b); v->clear(); }
}
void drop_range(const char * a, const char * e) {             // S().mu held, so nothing is running
    state & s = S(); auto in = [&](const void * p) { return p && (const char *) p >= a && (const char *) p < e; };
    if (!s.dev) return; wake();
    if (s.t4prep) { g6_discard(s.t4prep); s.t4prep = nullptr; }
    s.t4succ.clear(); s.t4last = nullptr;
    int n = 0;
    for (auto it = s.chains.begin(); it != s.chains.end();) {
        bool hit = !it->second.ok; for (const void * d : it->second.d) hit |= in(d);     // (one that could not be built may be possible with the next model)
        if (!hit) { ++it; continue; }
        if (it->second.ok) { free_chain(it->second); ++n; } it = s.chains.erase(it);
    }
    for (auto it = s.groups.begin(); it != s.groups.end();) {
        auto & g = it->second; bool own = false; for (const void * d : g.of) own |= in(d);
        if (g.p && own) { if (!g.p->cmd) free_packed(g.p); auto w = g.w; auto d = g.d; g = state::group(); g.w = w; g.d = d; ++n; }
        bool left = g.p != nullptr; for (size_t i = 0; i < g.w.size(); ++i) { if (in(g.d[i])) { g.w[i] = nullptr; g.d[i] = nullptr; } left |= g.w[i] != nullptr; }
        if (left) ++it; else it = s.groups.erase(it);
    }
    for (auto it = s.fc_cache.begin(); it != s.fc_cache.end();) {
        if (!in(it->first)) { ++it; continue; }
        if (!it->second->cmd) free_packed(it->second); it = s.fc_cache.erase(it); ++n;
    }
    bool moe = false; for (const auto & kv : s.moe_cache) moe |= in(kv.first);
    if (moe) { n += (int) s.moe_cache.size(); free_experts(); }
    for (auto it = s.wnames.begin(); it != s.wnames.end();) it = in(it->second.d) ? s.wnames.erase(it) : std::next(it);
    s.chain_w = 0; s.chain_seen = 0;
    const int m = att::drop_range(a, e);
    if (s.chains.empty() && s.groups.empty() && s.fc_cache.empty() && s.moe_cache.empty())   // no model left: the shared work buffers too
        { for (g6_buf ** b : { &s.t4in0, &s.t4in1, &s.t4out, &s.tin, &s.tout, &s.ch_in0, &s.ch_in1, &s.ch_out }) if (*b) { g6_buf_free(*b); *b = nullptr; } s.t4zb = 0; s.ch_H = s.ch_D = 0; }
    if (n || m) G6LOG("a llama.cpp buffer of %.0f MB is freed: dropped %d packed weights, %d attention layers\n", (e - a) / 1048576.0, n, m);
}

// ---------------------------------------------------------------- backend interface
const char * be_get_name(ggml_backend_t) { return "G6NPU"; }
void be_free(ggml_backend_t backend) { delete backend; }
ggml_status be_graph_compute(ggml_backend_t, ggml_cgraph * cgraph) {
    state & s = S(); std::lock_guard<std::mutex> lk(s.mu); wake();
    for (int i = 0; i < cgraph->n_nodes; ++i)          // register every group member up front, so the first member already sees
        if (cgraph->nodes[i]->op == GGML_OP_MUL_MAT) note_group_member(cgraph->nodes[i]->src[0]);   // a complete group
    std::vector<char> done(cgraph->n_nodes, 0);
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_tensor * node = cgraph->nodes[i];
        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || done[i]) continue;
        switch (node->op) {
            case GGML_OP_MUL_MAT: { const double a = now_ms(); if (!run_chain(cgraph, i, done)) run_mul_mat(node); s.t_mm += now_ms() - a; break; }
            case GGML_OP_ADD: case GGML_OP_RMS_NORM: case GGML_OP_MUL: case GGML_OP_GET_ROWS: glue_cpu(node); break;
            case GGML_OP_MUL_MAT_ID: if (is_exps(node->src[0], "ffn_down")) {                    // gate/up: fused into down
                const double a = now_ms(), pk = s.t_pack; const long c = s.n_calls; run_moe(node);
                const int b = node->src[2]->ne[1] > 1; s.t_moe[b] += now_ms() - a - (s.t_pack - pk); s.n_moe[b]++; s.n_moe_calls[b] += s.n_calls - c;
            } break;
            case GGML_OP_GLU: if (node->src[0] && node->src[0]->op == GGML_OP_MUL_MAT) glue_cpu(node); break;   // MoE GLU: fused into down
            case GGML_OP_FLASH_ATTN_EXT: att::run(node); break;
            case GGML_OP_SET_ROWS: att::set_rows(node); break;
            case GGML_OP_NONE: case GGML_OP_RESHAPE: case GGML_OP_VIEW: case GGML_OP_PERMUTE: case GGML_OP_TRANSPOSE: break;
            default: GGML_ABORT("g6npu: unsupported op %s", ggml_op_desc(node));
        }
    }
    s.last_use = now_ms();
    return GGML_STATUS_SUCCESS;
}
ggml_guid_t be_guid() { static ggml_guid guid = {0x67, 0x36, 0x6e, 0x70, 0x75, 0x2d, 0x74, 0x65, 0x6e, 0x73, 0x6f, 0x72, 0x2d, 0x67, 0x36, 0x01}; return &guid; }
const ggml_backend_i be_iface = {
    /* .get_name           = */ be_get_name,
    /* .free               = */ be_free,
    /* .set_tensor_async   = */ nullptr,
    /* .get_tensor_async   = */ nullptr,
    /* .set_tensor_2d_async= */ nullptr,
    /* .get_tensor_2d_async= */ nullptr,
    /* .cpy_tensor_async   = */ nullptr,
    /* .synchronize        = */ nullptr,
    /* .graph_plan_create  = */ nullptr,
    /* .graph_plan_free    = */ nullptr,
    /* .graph_plan_update  = */ nullptr,
    /* .graph_plan_compute = */ nullptr,
    /* .graph_compute      = */ be_graph_compute,
    /* .event_record       = */ nullptr,
    /* .event_wait         = */ nullptr,
    /* .graph_optimize     = */ nullptr,
};

const char * dev_get_name(ggml_backend_dev_t) { return "G6NPU"; }
const char * dev_get_description(ggml_backend_dev_t) { return "Google Tensor G6 NPU (libnpu_g6)"; }
void dev_get_memory(ggml_backend_dev_t, size_t * free, size_t * total) { *free = 0; *total = 0; }
enum ggml_backend_dev_type dev_get_type(ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_ACCEL; }
void dev_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    props->name = dev_get_name(dev); props->description = dev_get_description(dev); props->type = dev_get_type(dev);
    dev_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = { /* async */ false, /* host_buffer */ false, /* buffer_from_host_ptr */ true, /* events */ false };
}
ggml_backend_t dev_init_backend(ggml_backend_dev_t dev, const char *) {
    if (!ready()) return nullptr;
    return new ggml_backend{ be_guid(), be_iface, dev, nullptr };
}
ggml_backend_buffer_type_t dev_get_buffer_type(ggml_backend_dev_t) { return ggml_backend_cpu_buffer_type(); }
ggml_backend_buffer_t dev_buffer_from_host_ptr(ggml_backend_dev_t, void * ptr, size_t size, size_t) { return ggml_backend_cpu_buffer_from_ptr(ptr, size); }
// a weight matrix or MoE expert the NPU does not take. Asked while llama.cpp plans a graph, so a stop comes at start, not in the middle of a chat
void layer_on_cpu(const ggml_tensor * op) {
    const ggml_tensor * w = op->src[0], * x = op->src[1]; if (!is_weight(w) || !ggml_backend_buffer_is_host(w->buffer)) return;   // (not a weight, or a GPU has it)
    const long long N = w->ne[1], K = w->ne[0]; const char * why;
    if (op->op == GGML_OP_MUL_MAT_ID) why = !S().experts ? "MoE experts need G6NPU_EXPERTS=rot and a model file made for it" : "no NPU program for experts of this size";
    else if (N < 256 || K < 512) return;                       // small: glue
    else if (w->ne[2] != 1 || w->ne[3] != 1 || !ggml_is_contiguous(w)) why = "not a plain matrix";
    else if (x->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 || !ggml_is_contiguous(x)) why = "its input or output is not plain f32";
    else if (w->type != GGML_TYPE_F32 && !ggml_get_type_traits(w->type)->to_float) why = "weight type not known";
    else why = "no NPU program for this size";
    no_npu("%s, %lld x %lld %s: %s", w->name, N, K, ggml_type_name(w->type), why);
}
bool takes(const ggml_tensor * op) {
    std::lock_guard<std::mutex> lk(S().mu);                   // it notes weights: another thread may be computing, or freeing a model
    switch (op->op) {
        case GGML_OP_NONE: case GGML_OP_RESHAPE: case GGML_OP_VIEW: case GGML_OP_PERMUTE: case GGML_OP_TRANSPOSE: return true;
        case GGML_OP_MUL_MAT: { const bool ok = supports_mul_mat(op); if (ok) { const ggml_tensor * w = op->src[0]; note_group_member(w); if (w->data) { S().wnames[w->name] = { w, w->data }; watch(w); } } else layer_on_cpu(op); return ok; }
        case GGML_OP_MUL_MAT_ID: { const bool ok = supports_moe_node(op); if (!ok) layer_on_cpu(op); return ok; }
        case GGML_OP_SOFT_MAX: att::plain(op); return false;
        case GGML_OP_GLU: return supports_moe_node(op) || glue_ok(op);
        case GGML_OP_ADD: case GGML_OP_RMS_NORM: case GGML_OP_MUL: case GGML_OP_GET_ROWS: return glue_ok(op);
        case GGML_OP_FLASH_ATTN_EXT: return att::supports(op);
        case GGML_OP_SET_ROWS: return att::setrows_ok(op);
        default: return false;
    }
}
bool dev_supports_op(ggml_backend_dev_t, const ggml_tensor * op) { if (!ready()) return false; const bool ok = takes(op); if (!ok) on_cpu(op); return ok; }
bool dev_supports_buft(ggml_backend_dev_t, ggml_backend_buffer_type_t buft) { return ggml_backend_buft_is_host(buft); }
bool dev_offload_op(ggml_backend_dev_t, const ggml_tensor * op) {   // the scheduler places weightless FLASH_ATTN_EXT here only via this
    return ready() && op->op == GGML_OP_FLASH_ATTN_EXT && att::supports(op);
}
const ggml_backend_device_i dev_iface = {
    /* .get_name             = */ dev_get_name,
    /* .get_description      = */ dev_get_description,
    /* .get_memory           = */ dev_get_memory,
    /* .get_type             = */ dev_get_type,
    /* .get_props            = */ dev_get_props,
    /* .init_backend         = */ dev_init_backend,
    /* .get_buffer_type      = */ dev_get_buffer_type,
    /* .get_host_buffer_type = */ nullptr,
    /* .buffer_from_host_ptr = */ dev_buffer_from_host_ptr,
    /* .supports_op          = */ dev_supports_op,
    /* .supports_buft        = */ dev_supports_buft,
    /* .offload_op           = */ dev_offload_op,
    /* .event_new            = */ nullptr,
    /* .event_free           = */ nullptr,
    /* .event_synchronize    = */ nullptr,
};
const char * reg_get_name(ggml_backend_reg_t) { return "G6NPU"; }
size_t reg_get_device_count(ggml_backend_reg_t) {              // llama.cpp gives up when a device it was shown does not start, so with G6NPU_ALLOW_CPU=1 look first
    return getenv("G6NPU_DISABLE") || (allow_cpu() && !ready()) ? 0 : 1;
}
ggml_backend_dev_t reg_get_device(ggml_backend_reg_t reg, size_t index) {
    GGML_ASSERT(index == 0); static ggml_backend_device dev = { dev_iface, reg, nullptr }; return &dev;
}
void * reg_get_proc_address(ggml_backend_reg_t, const char *) { return nullptr; }
const ggml_backend_reg_i reg_iface = { reg_get_name, reg_get_device_count, reg_get_device, reg_get_proc_address };

} // namespace

ggml_backend_reg_t ggml_backend_g6npu_reg(void) {
    static ggml_backend_reg reg = { GGML_BACKEND_API_VERSION, reg_iface, nullptr };
    return &reg;
}
void ggml_backend_g6npu_stats(double * pack_ms, long * calls) { if (pack_ms) *pack_ms = S().t_pack; if (calls) *calls = S().n_calls; }

GGML_BACKEND_DL_IMPL(ggml_backend_g6npu_reg)
