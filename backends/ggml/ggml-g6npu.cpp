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
//   FLASH_ATTN_EXT  G6NPU_ATTN=1: attention over an int8 mirror of the KV cache on the NPU (ggml-g6npu-attn.inc).
// Everything else (norms, conv1d, router, KV cache, short-context attention) stays on llama.cpp's CPU backend.
// Env: G6NPU_KERNELS (template dir), G6NPU_EXPERTS=rot, G6NPU_DISABLE=1, G6NPU_VERBOSE=1, G6NPU_MAX_SLICES (4), G6NPU_IDLE_MS (wake-lock
// release after idle, default 500). Needs root (NPU device) and LD_LIBRARY_PATH=/system/lib64:/vendor/lib64 first.
#include "ggml-g6npu.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include "npu_g6.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <sys/mman.h>
#include <arm_neon.h>
#include <unistd.h>

namespace {

double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
bool verbose() { static int v = getenv("G6NPU_VERBOSE") ? 1 : 0; return v; }
#define G6LOG(...) do { if (verbose()) { fprintf(stderr, "[g6npu] " __VA_ARGS__); } } while (0)

struct tpl_fc { int N, K, rows, chunk; std::string dir; g6_prog * prog = nullptr; };
struct tpl_ex { int M; std::string map, dir, loop_dir; g6_prog * prog = nullptr, * loop = nullptr; g6_rotmap * rmap = nullptr; };

struct fc_graph { int rows; void * g; g6_buf * in; g6_buf * out; };
struct packed_fc {                       // one weight tensor (sliced along N when N = slices × template N)
    int N, K, slices, nt;               // nt = template N
    std::vector<g6_buf *> p1;           // per slice
    std::vector<std::vector<fc_graph>> graphs;   // [slice][bucket]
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
    tpl_ex ex;
    void * ex_graph = nullptr;
    bool ex_loop = false; int loop_n = 8;         // looped program on; chunks per batch call
    std::vector<g6_buf *> ex_in1, ex_out1;        // looped program, one-token ring (small buffers: flush cost is per buffer)
    std::vector<g6_buf *> ex_in, ex_out;          // ring of in-flight expert slots
    std::unordered_map<const void *, packed_fc *> fc_cache;   // key: weight data pointer (or first member's, for groups)
    struct group {                                            // weights sharing one input → one NPU call (q|k|v, gate|up)
        std::vector<const ggml_tensor *> w; std::vector<int> off; int ntot = 0; packed_fc * p = nullptr; bool tried = false;
        std::vector<float> x, y; int64_t M = 0; unsigned served = 0;   // last fused result, valid while the input matches
    };
    std::map<std::string, group> groups;                      // "L.attn" / "L.ffn"
    std::unordered_map<const void *, packed_moe *> moe_cache; // key: down_exps data pointer
    std::vector<float> scratch;
    std::atomic<double> last_use{0};
    bool awake = true;
    std::thread idle;
    int idle_ms = 500;
    double t_pack = 0, t_mm = 0;               // packing; wall time in run_mul_mat (G6NPU_PROF=1 prints at exit)
    double t_moe[2] = {0, 0}, t_wait[2] = {0, 0};   // run_moe wall time without packing / time blocked on the NPU: [decode, batch]
    long n_calls = 0, n_moe[2] = {0, 0}, n_moe_calls[2] = {0, 0};
};
state & S() { static state s; return s; }
std::string & attn_dir() { static std::string d; return d; }   // manifest `attn <dir>` (ggml-g6npu-attn.inc)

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
    const tpl_fc * t = find_fc(N, K, 16); return t && N / t->N <= max_slices;
}

std::string kernels_dir() {
    if (const char * e = getenv("G6NPU_KERNELS")) return e;
    return "/data/data/com.termux/files/home/agents/claude/workspace/Tensor_G6_runtime/kernels";
}

bool init_state() {
    state & s = S();
    if (getenv("G6NPU_DISABLE")) return false;
    setenv("G6_MPS", "6", 0); setenv("G6_WL_TPU", "6", 0); setenv("G6_WL_MEM", "6", 0); setenv("G6_NOLOCK", "1", 0);
    if (const char * e = getenv("G6NPU_IDLE_MS")) s.idle_ms = atoi(e);
    std::string kd = kernels_dir(); FILE * f = fopen((kd + "/manifest.txt").c_str(), "r");
    if (!f) { GGML_LOG_WARN("g6npu: no %s/manifest.txt — backend disabled\n", kd.c_str()); return false; }
    char line[512];
    while (fgets(line, sizeof line, f)) {
        if (line[0] == '#') continue; char kind[16], a[256], b[256]; int N, K, R, C, M;
        if (sscanf(line, "%15s", kind) != 1) continue;
        if (!strcmp(kind, "fc") && sscanf(line, "%*s %d %d %d %d %255s", &N, &K, &R, &C, a) == 5) s.fcs.push_back({N, K, R, C, kd + "/" + a});
        else if (!strcmp(kind, "expert") && sscanf(line, "%*s %d %255s %255s", &M, a, b) == 3) { s.ex.M = M; s.ex.map = kd + "/" + a; s.ex.dir = kd + "/" + b; }
        else if (!strcmp(kind, "exloop") && sscanf(line, "%*s %255s", a) == 1) s.ex.loop_dir = kd + "/" + a;
        else if (!strcmp(kind, "attn") && sscanf(line, "%*s %255s", a) == 1) attn_dir() = kd + "/" + a;
    }
    fclose(f);
    s.dev = g6_open(6);
    if (!s.dev) { GGML_LOG_WARN("g6npu: g6_open failed (root + LD_LIBRARY_PATH=/system/lib64:/vendor/lib64 needed) — backend disabled\n"); return false; }
    for (auto & t : s.fcs) { t.prog = g6_load(s.dev, t.dir.c_str()); if (!t.prog) { GGML_LOG_WARN("g6npu: cannot load %s\n", t.dir.c_str()); return false; } }
    const char * ex = getenv("G6NPU_EXPERTS");
    if (ex && !strcmp(ex, "rot") && !s.ex.dir.empty()) {
        s.ex.rmap = g6_rotmap_load(s.ex.map.c_str()); s.ex.prog = g6_load(s.dev, s.ex.dir.c_str());
        s.experts = s.ex.rmap && s.ex.prog;
        if (!s.experts) GGML_LOG_WARN("g6npu: expert template/map not loaded — experts stay on CPU\n");
        const char * el = getenv("G6NPU_EXLOOP");
        if (s.experts && s.ex.M == 16 && !s.ex.loop_dir.empty() && !(el && !strcmp(el, "0"))) {
            s.ex.loop = g6_load(s.dev, s.ex.loop_dir.c_str()); s.ex_loop = s.ex.loop != nullptr;
            if (!s.ex_loop) GGML_LOG_WARN("g6npu: cannot load looped expert program %s — one call per expert\n", s.ex.loop_dir.c_str());
            if (const char * e = getenv("G6NPU_LOOP_N")) s.loop_n = std::max(1, std::min(LOOP_MAXN, atoi(e)));
        }
    }
    s.last_use = now_ms();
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
        fprintf(stderr, "[g6npu] prof: mul_mat %.1f ms, all calls %ld, pack %.0f ms\n", st.t_mm, st.n_calls, st.t_pack); });
    GGML_LOG_INFO("g6npu: Tensor G6 NPU ready: %zu FC templates, experts %s (%s)\n", s.fcs.size(),
                  s.experts ? (s.ex_loop ? "on (rotated, looped)" : "on (rotated)") : "off", kd.c_str());
    return true;
}
bool ready() { static bool ok = init_state(); return ok; }

void wake() { state & s = S(); if (!s.awake) { g6_wake(s.dev, 1); s.awake = true; } s.last_use = now_ms(); }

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
packed_fc * pack_fc_multi(const std::vector<const ggml_tensor *> & ws) {
    state & s = S(); const ggml_tensor * w = ws[0]; auto it = s.fc_cache.find(w->data); if (it != s.fc_cache.end() && ws.size() == 1) return it->second;
    int N = 0; const int K = (int) w->ne[0]; for (auto * t : ws) { if ((int) t->ne[0] != K) return nullptr; N += (int) t->ne[1]; }
    const tpl_fc * t16 = find_fc(N, K, 16), * t128 = find_fc(N, K, 128);
    if (!t16 || (ws.size() > 1 && t16->N != N)) return nullptr;            // groups need an exact template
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
void fc_compute(packed_fc * p, const float * X, size_t xs, int64_t M, float * Y, size_t ys) {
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
void run_mul_mat(ggml_tensor * dst) {
    state & s = S(); const ggml_tensor * w = dst->src[0], * x = dst->src[1]; const int64_t M = ggml_nrows(x);
    std::string key; int idx = -1;
    if (!getenv("G6NPU_NOGROUP") && group_of(w, key, idx)) {
        auto & g = s.groups[key]; const int nmem = key.find(".attn") != std::string::npos ? 3 : 2;
        if ((int) g.w.size() < nmem) g.w.resize(nmem, nullptr);
        g.w[idx] = w;
        bool all = true; for (auto * t : g.w) all = all && t;
        if (all && !g.p && !g.tried) {
            g.tried = true; g.p = pack_fc_multi(g.w);
            if (g.p) { g.off.assign(nmem, 0); g.ntot = 0; for (int i = 0; i < nmem; ++i) { g.off[i] = g.ntot; g.ntot += (int) g.w[i]->ne[1]; } }
        }
        // group if its largest bucket is not smaller than the member's own (else large prefill batches loop more)
        auto max_rows = [](const packed_fc * q) { int r = 0; for (auto & gg : q->graphs[0]) r = std::max(r, gg.rows); return r; };
        const int mrows = find_fc((int) w->ne[1], (int) w->ne[0], 128) ? 128 : 16;
        if (g.p && ggml_is_contiguous(x) && (max_rows(g.p) >= mrows || 2 * M <= max_rows(g.p))) {
            const size_t xb = (size_t) M * x->ne[0] * sizeof(float); const int n = (int) w->ne[1];
            const bool hit = g.M == M && !(g.served & (1u << idx)) && g.x.size() * sizeof(float) == xb && !memcmp(g.x.data(), x->data, xb);
            if (!hit) {                                                                        // run the fused call for all members
                g.x.assign((const float *) x->data, (const float *) x->data + (size_t) M * x->ne[0]); g.M = M; g.served = 0;
                g.y.resize((size_t) M * g.ntot);
                fc_compute(g.p, (const float *) x->data, x->nb[1], M, g.y.data(), (size_t) g.ntot * sizeof(float));
            }
            for (int64_t t = 0; t < M; ++t) memcpy((char *) dst->data + t * dst->nb[1], g.y.data() + (size_t) t * g.ntot + g.off[idx], n * sizeof(float));
            g.served |= 1u << idx;
            return;
        }
    }
    packed_fc * p = pack_fc(w); GGML_ASSERT(p && "g6npu: weight not packable");
    fc_compute(p, (const float *) x->data, x->nb[1], M, (float *) dst->data, dst->nb[1]);
}

// ---------------------------------------------------------------- MoE (fused rotated expert program)
bool is_exps(const ggml_tensor * w, const char * kind) { return w && strstr(w->name, kind) && strstr(w->name, "_exps"); }
packed_moe * pack_moe(const ggml_tensor * gate, const ggml_tensor * up, const ggml_tensor * down) {
    state & s = S(); auto it = s.moe_cache.find(down->data); if (it != s.moe_cache.end()) return it->second;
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
    release_src(gate); release_src(up); release_src(down);
    s.t_pack += now_ms() - a; s.moe_cache[down->data] = p; G6LOG("packed %s: %d experts in %.0f ms\n", down->name, E, now_ms() - a);
    return p;
}
void fwht_rot(const float * x, const int8_t * d1, float * v) {        // R1 x = H2048 (d1 ⊙ x) / sqrt(2048)
    const int D = 2048; for (int i = 0; i < D; ++i) v[i] = x[i] * d1[i];
    for (int h = 1; h < D; h <<= 1) for (int b = 0; b < D; b += 2 * h) for (int j = b; j < b + h; ++j) { float a = v[j], c = v[j + h]; v[j] = a + c; v[j + h] = a - c; }
    const float k = 1.0f / std::sqrt((float) D); for (int i = 0; i < D; ++i) v[i] *= k;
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

// ---------------------------------------------------------------- backend interface
const char * be_get_name(ggml_backend_t) { return "G6NPU"; }
void be_free(ggml_backend_t backend) { delete backend; }
ggml_status be_graph_compute(ggml_backend_t, ggml_cgraph * cgraph) {
    state & s = S(); std::lock_guard<std::mutex> lk(s.mu); wake();
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_tensor * node = cgraph->nodes[i];
        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) continue;
        switch (node->op) {
            case GGML_OP_MUL_MAT: { const double a = now_ms(); run_mul_mat(node); s.t_mm += now_ms() - a; break; }
            case GGML_OP_MUL_MAT_ID: if (is_exps(node->src[0], "ffn_down")) {                    // gate/up: fused into down
                const double a = now_ms(), pk = s.t_pack; const long c = s.n_calls; run_moe(node);
                const int b = node->src[2]->ne[1] > 1; s.t_moe[b] += now_ms() - a - (s.t_pack - pk); s.n_moe[b]++; s.n_moe_calls[b] += s.n_calls - c;
            } break;
            case GGML_OP_GLU: break;                                                              // fused
            case GGML_OP_FLASH_ATTN_EXT: att::run(node); break;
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
bool dev_supports_op(ggml_backend_dev_t, const ggml_tensor * op) {
    if (!ready()) return false;
    switch (op->op) {
        case GGML_OP_NONE: case GGML_OP_RESHAPE: case GGML_OP_VIEW: case GGML_OP_PERMUTE: case GGML_OP_TRANSPOSE: return true;
        case GGML_OP_MUL_MAT: return supports_mul_mat(op);
        case GGML_OP_MUL_MAT_ID: case GGML_OP_GLU: return supports_moe_node(op);
        case GGML_OP_FLASH_ATTN_EXT: return att::supports(op);
        default: return false;
    }
}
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
size_t reg_get_device_count(ggml_backend_reg_t) { return getenv("G6NPU_DISABLE") ? 0 : 1; }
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
