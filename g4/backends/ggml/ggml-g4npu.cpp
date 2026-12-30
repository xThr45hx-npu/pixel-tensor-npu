// ggml-g4npu — Tensor G4 (Pixel 9) NPU backend for ggml / llama.cpp on libnpu_g4 (raw kernel driver ioctls, no vendor libs).
//
// An ACCEL device (like BLAS): weights stay in llama.cpp's CPU buffers. On first use each dense weight [N, K] is packed
// into its own copy of a precompiled FULLY_CONNECTED template (beta SDK, Tensor_G4) using the params layout measured on
// the NPU, and loaded as its own NPU graph (G3/G4 programs bind their params at load; no per-call weight swap yet).
//   i4   (default when the manifest has it): INT4 template, per-tensor scale 1, so the NPU returns sum_k q[n,k] x[k]
//        exactly (bf16 MAC, f32 accumulate). The backend quantizes each row to int4 with its own scale (clip search) and
//        applies the scale on the host; with G4NPU_HR=1 (default) rows and inputs are first rotated by a block Hadamard
//        R = H_B diag(d) / sqrt(B) (B = largest power of two dividing K, fixed-seed signs d): y = (R w) . (R x).
//        layout file: int32 N, K, C, uint32 base[N], cls[N], off[C*K]; params nibble e = base[n] + off[cls[n]][k]
//        (byte e>>1, high nibble if e&1, value q+8)
//   bf16 (G4NPU_W=bf16): f32-weight template (params = bf16), layout element(n,k) = base[n] + (k>>1)*S + (k&1).
// MUL_MAT runs on the NPU for any number of activation rows (16-row programs take 16 per call, one-row programs one).
// G4NPU_MAX_M=n (with G4NPU_ALLOW_CPU=1) leaves batches of more than n rows to the CPU, for comparisons.
// The NPU does the work: where it cannot (no program for a matrix, experts or attention), llama.cpp stops at start with the reason.
// G4NPU_ALLOW_CPU=1 (default off) goes on on the CPU with a warning instead (see no_npu).
// MoE experts (G4NPU_EXPERTS=rot, GGUF with Gnarl's rotated per-channel Q4_0 experts, e.g. npu-recipe-thinkswitch3):
// MUL_MAT_ID(gate) + MUL_MAT_ID(up) + GLU(swiglu) + MUL_MAT_ID(down) run fused at the down node, per (token, expert):
// x' = H2048 (d1 . x) / sqrt(2048) on the host; NPU int4 gate|up program (3584 x 2048); host scales + silu(g) * u +
// blockdiag(H256)/16; NPU int4 down program (2048 x 1792); host scales. The Q4_0 nibbles are used verbatim (row scale = the
// block scale, required equal across the row). Rotated experts are wrong on the CPU, so every token count is taken.
// Absorb mode (G4NPU_ABSORB=1, default): the backend also claims every op the CPU backend supports except matmuls without an
// NPU template, and runs those small ops inline on an internal single-thread CPU backend
// (G4NPU_CPU_THREADS, default 1). The scheduler then sees one long G4NPU segment per token instead of ~160 CPU<->NPU
// hops (each hop costs a thread-pool wake or a spinning pool: measured 74 ms/token with --poll 0). Use -fa on.
// Clocks: the G4's DRAM controller (devfreq_mif, interactive governor) follows CPU load and ignores NPU traffic (idles at
// 421-546 MHz), and while the phone dozes the NPU clock (devfreq rio, powersave governor) sits at 226 MHz: together 2.5-6x
// slower per call. While the NPU is in use the backend raises both floors (G4NPU_MIF kHz, default 3744000; G4NPU_TPU_HZ,
// default 1119000000; 0 = leave alone) and restores them after G4NPU_IDLE_MS (500) of no NPU work. libnpu_g4
// itself asks for the top levels while programs run (since 2026-12-25; G4_WL_TPU / G4_WL_MEM would hold them while idle too).
// Env: G4NPU_KERNELS (dir with manifest.txt), G4NPU_W=i4|bf16, G4NPU_HR=0|1, G4NPU_DISABLE=1, G4NPU_VERBOSE=1,
// G4NPU_MAX_M, G4NPU_KEEP_SRC=1, G4NPU_MIF, G4NPU_TPU_HZ, G4NPU_IDLE_MS, G4NPU_EXPERTS=rot, G4NPU_EXPERT_CLIENTS (NPU clients for the fused experts, default 4; 0: share the main one), G4NPU_MAX_VIEWS, G4NPU_STATS_FROM, G4NPU_ASYNC (3: queue independent calls; bit 0 MUL_MAT groups, bit 1 MoE), G4NPU_PREPACK (1), G4NPU_PIN (core for the NPU driver thread; default the fastest, -1 off), G4NPU_CPU_THREADS_BATCH (1: extra threads only spun in barriers — 781-token prompt 96 -> 142 tok/s with 1), G4NPU_UCLAMP (512: uclamp.min of the driver thread, 0 off), G4NPU_ATTN (1 when attn programs are in the manifest; needs a non-turbo KV cache), G4NPU_ATTN_CHECK (1: recompute every NPU attention on the CPU and report cos). Needs root (/dev/edgetpu, devfreq). Run llama.cpp with --no-repack.
#include "ggml-g4npu.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include "npu_g4.h"
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <atomic>
#include <functional>
#include <map>
#include <mutex>
#include <set>
#include <thread>
#include <string>
#include <unordered_map>
#include <vector>

#include <sched.h>
#include <sys/syscall.h>
#include <sys/mman.h>
#include <unistd.h>

namespace {

double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
bool verbose() { static int v = getenv("G4NPU_VERBOSE") ? 1 : 0; return v; }
// The NPU does the work. Where it cannot, stop and say why: a run that slips onto the CPU looks healthy, and is slow and hot.
// Not meant by this: the small steps between programs (norms, RoPE, router, conv, KV cache), which this backend still does on the CPU.
bool allow_cpu() { static const bool a = getenv("G4NPU_ALLOW_CPU") && atoi(getenv("G4NPU_ALLOW_CPU")) != 0; return a; }
__attribute__((format(printf, 1, 2))) void no_npu(const char * fmt, ...) {   // returns only with G4NPU_ALLOW_CPU=1
    char why[1200]; va_list ap; va_start(ap, fmt); vsnprintf(why, sizeof why, fmt, ap); va_end(ap);
    static std::mutex mu; std::lock_guard<std::mutex> lk(mu);
    if (allow_cpu()) {
        static std::set<std::string> said; if (said.insert(why).second) fprintf(stderr, "g4npu: on the CPU: %s\n", why);   // not the ggml log: llama.cpp mutes that while it plans
        return;
    }
    fflush(stdout);
    fprintf(stderr, "\ng4npu: STOPPED, this would run on the CPU: %s\n"
                    "g4npu: G4NPU_ALLOW_CPU=1 allows the CPU where the NPU cannot do it, G4NPU_DISABLE=1 leaves the NPU out.\n", why);
    fflush(stderr); _exit(1);                                  // no abort(): its backtrace would bury the message
}
#define G4LOG(...) do { if (verbose()) { fprintf(stderr, "[g4npu] " __VA_ARGS__); } } while (0)

enum wkind { W_BF16, W_I4 };
struct tpl {                                  // one FC template program
    wkind kind = W_BF16; int N = 0, K = 0, S = 0, M = 1; std::string name;   // M: rows per call (batched template)
    std::vector<uint32_t> base;               // per output row
    std::vector<uint32_t> cls, off;           // i4: row class, per-class input-column offsets [C*K]
    int C = 0;
    std::vector<uint8_t> img;                 // the template DGC0 bytes
    size_t po = 0, ps = 0;                    // params segment offset / size in img
};
struct packed { g4_model * m = nullptr; const tpl * t = nullptr; std::vector<float> scale; bool hr = false; std::vector<g4_model *> sl; std::vector<g4_buf *> outs; std::vector<float> stage; };   // sl: N-slices (lm_head); outs: private outputs (queued runs)
struct packed_moe { std::vector<g4_buf *> gu, dn, fx; std::vector<std::vector<float>> s_gu, s_dn; int id = 0; struct moe_client * mc = nullptr; std::vector<g4_model *> vm; std::vector<uint64_t> used; };   // per-expert params buffers (views)

// Fused experts run in NPU clients of their own: the firmware's graph limit is per client, so views can stay loaded.
struct moe_client { g4_dev * dev = nullptr; g4_model * base = nullptr; std::vector<g4_buf *> in, out; std::vector<packed_moe *> layers; int n_views = 0; };

constexpr int MM_DEPTH = 4;   // chunks of one MUL_MAT group in flight at once
struct state {
    std::mutex mu;
    g4_dev * dev = nullptr;
    std::vector<tpl> tpls;
    std::unordered_map<const void *, packed *> cache;     // key: weight data pointer
    std::unordered_map<size_t, g4_buf *> bufs;            // I/O buffers shared by size (calls are sequential)
    int max_m = INT_MAX; wkind want = W_I4; bool hr = true; int max_slices = 16, n_resident = 0;
    bool experts = false; const tpl * t_gu = nullptr, * t_dn = nullptr; g4_model * base_gu = nullptr, * base_dn = nullptr; int n_moe = 0;
    tpl fx; bool has_fx = false; size_t fx_off[4] = {0, 0, 0, 0}; g4_model * base_fx = nullptr; std::vector<moe_client *> mcs; int max_clients = 4; bool no_root = false;   // fused expert program
    struct view_ent { uint64_t key; g4_model * m; uint64_t used; }; std::vector<view_ent> views; uint64_t tick = 0; int max_views = 150; long v_hit = 0, v_miss = 0; std::vector<float> d1; std::unordered_map<const void *, packed_moe *> moe_cache;
    long mif_boost = 3744000, tpu_boost = 1119000000; std::string mif_orig, tpu_orig; bool boosted = false; int idle_ms = 500; std::atomic<double> last_use{0};
    bool absorb = true; ggml_backend_t cpu = nullptr; ggml_backend_set_n_threads_t set_threads = nullptr; int cpu_threads = 1, cpu_threads_batch = 1, cur_threads = 1, pin_cpu = -2, uclamp = 512; cpu_set_t orig_mask; bool have_mask = false;
    // NPU attention (decode): fp16 K/V mirror per attention layer in uncached NPU memory, segments of attn_seg cells, each
    // K [8][seg][64] then V [8][seg][64]; chunk programs per bucket length B (manifest "attn <B> <name>"), merged on the host
    struct attn_prog { int B = 0; std::string name; std::vector<uint8_t> img; g4_model * m = nullptr; };
    struct kv_mirror { std::vector<g4_buf *> seg; std::vector<uint8_t> written; bool bad = false; };
    std::vector<attn_prog> aps, aps16; int attn_seg = 0;   // aps16: 16-token chunk programs (prompts), same buckets
    std::vector<g4_buf *> b_mask, b_o, b_ml; g4_buf * b_q = nullptr; long n_attn16 = 0; double t_attn16 = 0;
    bool attn_on = false; std::map<int, kv_mirror> kvm;
    std::vector<g4_buf *> at_mask, at_o, at_ml; g4_buf * at_q = nullptr; std::vector<std::vector<float>> at_mshadow; std::vector<int> at_mB; long n_attn = 0, n_attn_cpu = 0, n_chk = 0, n_resync = 0; double t_resync = 0; double t_attn = 0, chk_min_cos = 2, chk_sum_cos = 0, chk_max_rel = 0; int attn_check = 0;
    bool async = true; int async_mask = 3; std::unordered_map<const ggml_tensor *, packed *> ready;   // queued submission; MUL_MATs run ahead of their node
    std::map<int, g4_buf *> in_rot[MM_DEPTH], in_plain[MM_DEPTH]; long n_groups = 0;
    double f_sum = 0; long f_n = 0;   // NPU clock, read once per token
    double t_pack = 0, t_npu = 0, t_be = 0, t_view = 0, t_host = 0, t_cpu = 0, t_hr = 0, t_gap = 0, t_lock = 0, t_end = 0, pf_be = 0, pf_npu = 0, pf_cpu = 0; long n_calls = 0, n_packed = 0, n_graphs = 0, n_tok = 0, stats_from = 0;
};
state & S() { static state s; return s; }

bool read_file(const std::string & p, std::vector<uint8_t> & out) {
    FILE * f = fopen(p.c_str(), "rb"); if (!f) return false;
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET); out.resize((size_t) n);
    bool ok = fread(out.data(), 1, (size_t) n, f) == (size_t) n; fclose(f); return ok;
}
std::string kernels_dir() {
    if (const char * e = getenv("G4NPU_KERNELS")) return e;
    return "/data/local/tmp/lfm/g4npu_kernels";
}
bool load_tpl(const std::string & dir, wkind kind, int N, int K, const std::string & name, tpl & t, int M = 1) {
    t.kind = kind; t.N = N; t.K = K; t.M = M; t.name = name;
    if (!read_file(dir + "/" + name + ".dgc0", t.img)) { GGML_LOG_WARN("g4npu: cannot read %s.dgc0\n", name.c_str()); return false; }
    std::vector<uint8_t> lay; if (!read_file(dir + "/" + name + ".lay", lay) || lay.size() < 12) { GGML_LOG_WARN("g4npu: cannot read %s.lay\n", name.c_str()); return false; }
    int32_t hdr[3]; memcpy(hdr, lay.data(), 12);
    const int C = kind == W_I4 ? hdr[2] : 0;
    const size_t want = 12 + 4 * (size_t) N + (kind == W_I4 ? 4 * (size_t) N + 4 * (size_t) C * K : 0);
    if (hdr[0] != N || hdr[1] != K || (kind == W_I4 && C < 1) || lay.size() != want) { GGML_LOG_WARN("g4npu: %s.lay does not match %dx%d\n", name.c_str(), N, K); return false; }
    t.S = hdr[2]; t.base.resize(N); memcpy(t.base.data(), lay.data() + 12, 4 * (size_t) N);
    if (kind == W_I4) {
        t.C = C; t.cls.resize(N); t.off.resize((size_t) C * K);
        memcpy(t.cls.data(), lay.data() + 12 + 4 * (size_t) N, 4 * (size_t) N); memcpy(t.off.data(), lay.data() + 12 + 8 * (size_t) N, 4 * (size_t) C * K);
        for (int n = 0; n < N; ++n) if ((int) t.cls[n] >= C) { GGML_LOG_WARN("g4npu: %s bad row class\n", name.c_str()); return false; }
    }
    g4_info info; char err[256];
    if (g4_parse(t.img.data(), t.img.size(), &info, err, sizeof err)) { GGML_LOG_WARN("g4npu: %s: %s\n", name.c_str(), err); return false; }
    for (int i = 0; i < info.nseg; ++i) if (!info.seg[i].scratch && strstr(info.seg[i].name, "params")) { t.po = info.wrapper + info.seg[i].off; t.ps = info.seg[i].size; }
    if (!t.ps || info.nin != 1 || info.nout != 1 || info.in[0].size != 4u * K * M || info.out[0].size != 4u * N * M) {
        GGML_LOG_WARN("g4npu: %s is not a [%d,%d] -> [%d,%d] f32 FC with a params segment\n", name.c_str(), M, K, M, N); return false;
    }
    uint64_t mx = 0;
    if (kind == W_BF16) { for (int n = 0; n < N; ++n) mx = std::max<uint64_t>(mx, (uint64_t) t.base[n] + (uint64_t) ((K - 1) >> 1) * t.S + 1); mx = 2 * mx + 1; }
    else { uint32_t mo = *std::max_element(t.off.begin(), t.off.end()); for (int n = 0; n < N; ++n) mx = std::max<uint64_t>(mx, (uint64_t) t.base[n] + mo); mx = mx / 2; }
    if (mx >= t.ps) { GGML_LOG_WARN("g4npu: %s layout out of range\n", name.c_str()); return false; }
    return true;
}
const char * MIF_MIN = "/sys/class/devfreq/17000010.devfreq_mif/min_freq";
const char * TPU_MIN = "/sys/class/devfreq/1a000000.rio/min_freq";
std::string read_line(const char * p) { char b[64] = {0}; FILE * f = fopen(p, "r"); if (!f) return ""; if (!fgets(b, sizeof b, f)) b[0] = 0; fclose(f); std::string s(b); while (!s.empty() && (s.back() == '\n' || s.back() == ' ')) s.pop_back(); return s; }
bool write_line(const char * p, const std::string & v) { FILE * f = fopen(p, "w"); if (!f) return false; bool ok = fputs(v.c_str(), f) >= 0; ok = (fclose(f) == 0) && ok; return ok; }
void mif_set(bool on) {                       // caller holds s.mu
    state & s = S(); if ((s.mif_boost <= 0 && s.tpu_boost <= 0) || on == s.boosted) return;
    if (on) {
        if (s.mif_boost > 0) { if (s.mif_orig.empty()) s.mif_orig = read_line(MIF_MIN); write_line(MIF_MIN, std::to_string(s.mif_boost)); }
        if (s.tpu_boost > 0) { if (s.tpu_orig.empty()) s.tpu_orig = read_line(TPU_MIN); write_line(TPU_MIN, std::to_string(s.tpu_boost)); }
        s.boosted = true;
    } else {
        if (!s.mif_orig.empty()) write_line(MIF_MIN, s.mif_orig);
        if (!s.tpu_orig.empty()) write_line(TPU_MIN, s.tpu_orig);
        s.boosted = false;
    }
}
void mif_restore_atexit() { state & s = S(); std::lock_guard<std::mutex> lk(s.mu); mif_set(false); }
bool init_state() {
    state & s = S();
    if (getenv("G4NPU_DISABLE")) return false;
    if (const char * e = getenv("G4NPU_MAX_M")) s.max_m = std::max(1, atoi(e));
    if (const char * e = getenv("G4NPU_W")) s.want = strcmp(e, "bf16") ? W_I4 : W_BF16;
    if (const char * e = getenv("G4NPU_HR")) s.hr = atoi(e) != 0;
    std::string kd = kernels_dir(); FILE * f = fopen((kd + "/manifest.txt").c_str(), "r");
    if (!f) { no_npu("cannot read %s/manifest.txt (set G4NPU_KERNELS to the folder with the NPU programs)", kd.c_str()); return false; }
    char line[512]; int n_bf = 0, n_i4 = 0;
    while (fgets(line, sizeof line, f)) {
        if (line[0] == '#') continue; char kind[16], name[256]; int N, K;
        unsigned long o0, o1, o2, o3;
        int fm = 1;
        if (sscanf(line, "%15s %255s %lu %lu %lu %lu %d", kind, name, &o0, &o1, &o2, &o3, &fm) >= 6 && !strcmp(kind, "fx")) {   // fused expert [rows]
            s.fx.name = name; if (!read_file(kd + "/" + std::string(name) + ".dgc0", s.fx.img)) { GGML_LOG_WARN("g4npu: cannot read %s.dgc0\n", name); continue; }
            g4_info info; char err[256];
            if (g4_parse(s.fx.img.data(), s.fx.img.size(), &info, err, sizeof err)) { GGML_LOG_WARN("g4npu: %s: %s\n", name, err); continue; }
            for (int i = 0; i < info.nseg; ++i) if (!info.seg[i].scratch && strstr(info.seg[i].name, "params")) { s.fx.po = info.wrapper + info.seg[i].off; s.fx.ps = info.seg[i].size; }
            s.fx_off[0] = o0; s.fx_off[1] = o1; s.fx_off[2] = o2; s.fx_off[3] = o3; s.fx.M = std::max(1, fm); s.has_fx = s.fx.ps > o3 + 2 * 2048;
            if (info.in[0].size != 4u * 2048 * s.fx.M) { GGML_LOG_WARN("g4npu: %s input is not [%d, 2048]\n", name, s.fx.M); s.has_fx = false; }
            continue;
        }
        { int AB = 0; char an[256];
          if (!strncmp(line, "attn ", 5) && sscanf(line, "attn %d %255s", &AB, an) == 2) {                // attention chunk program for KV bucket length AB
              S().aps.emplace_back(); auto & a = S().aps.back(); a.B = AB; a.name = an;
              if (!read_file(kd + "/" + std::string(an) + ".dgc0", a.img)) { GGML_LOG_WARN("g4npu: cannot read %s.dgc0\n", an); S().aps.pop_back(); }
              continue;
          }
          if (!strncmp(line, "attn16 ", 7) && sscanf(line, "attn16 %d %255s", &AB, an) == 2) {              // 16-query-token chunk program (prompt attention)
              S().aps16.emplace_back(); auto & a = S().aps16.back(); a.B = AB; a.name = an;
              if (!read_file(kd + "/" + std::string(an) + ".dgc0", a.img)) { GGML_LOG_WARN("g4npu: cannot read %s.dgc0\n", an); S().aps16.pop_back(); }
              continue;
          } }
        int TM = 1; if (sscanf(line, "%15s %d %d %255s %d", kind, &N, &K, name, &TM) < 4) continue;
        wkind k = !strcmp(kind, "fc") ? W_BF16 : !strcmp(kind, "i4") ? W_I4 : (wkind) -1;
        if ((int) k < 0) continue;
        s.tpls.emplace_back(); if (!load_tpl(kd, k, N, K, name, s.tpls.back(), std::max(1, TM))) { fclose(f); no_npu("cannot load the NPU program %s/%s, see above", kd.c_str(), name); return false; }
        (k == W_I4 ? n_i4 : n_bf)++;
    }
    fclose(f);
    s.dev = g4_open();
    if (!s.dev) { no_npu("the NPU cannot be opened, the libnpu_g4 lines above say why"); return false; }
    if (const char * ex = getenv("G4NPU_EXPERTS"); ex && !strcmp(ex, "rot")) {
        for (auto & t : s.tpls) if (t.kind == W_I4) { if (t.N == 3584 && t.K == 2048) s.t_gu = &t; if (t.N == 2048 && t.K == 1792) s.t_dn = &t; }
        std::vector<uint8_t> d; if (read_file(kd + "/lfm2moe_d1.bin", d) && d.size() == 2048) { s.d1.resize(2048); for (int i = 0; i < 2048; ++i) s.d1[i] = (float) (int8_t) d[i]; }
        s.experts = s.t_gu && s.t_dn && !s.d1.empty();
        if (s.experts && s.has_fx && s.t_dn->M != s.fx.M) { GGML_LOG_WARN("g4npu: fused expert has %d rows but the i4 2048x1792 layout is for %d — fused path off\n", s.fx.M, s.t_dn->M); s.has_fx = false; }
        if (!s.experts) no_npu("the MoE experts: i4 3584x2048, i4 2048x1792 or lfm2moe_d1.bin is missing in %s", kd.c_str());
    }
    if (!s.aps.empty()) {
        std::sort(s.aps.begin(), s.aps.end(), [](const state::attn_prog & a, const state::attn_prog & b) { return a.B < b.B; });
        std::sort(s.aps16.begin(), s.aps16.end(), [](const state::attn_prog & a, const state::attn_prog & b) { return a.B < b.B; });
        if (!s.aps16.empty() && s.attn_seg % s.aps16.back().B) { no_npu("attention of prompts: the largest attn16 bucket must divide the largest attn bucket (%s/manifest.txt)", kd.c_str()); s.aps16.clear(); }
        s.attn_seg = s.aps.back().B; s.attn_on = !getenv("G4NPU_ATTN") || atoi(getenv("G4NPU_ATTN")) != 0;
        if (const char * e = getenv("G4NPU_ATTN_CHECK")) s.attn_check = atoi(e);   // recompute every NPU attention on the CPU, compare
    }
    if (const char * e = getenv("G4NPU_MAX_VIEWS")) s.max_views = std::max(2, atoi(e));
    s.no_root = g4_no_root(s.dev); if (s.no_root) s.max_clients = 6;       // helper processes: all 704 expert views have to stay loaded (~150 per process)
    if (const char * e = getenv("G4NPU_EXPERT_CLIENTS")) s.max_clients = std::max(0, atoi(e));
    if (const char * e = getenv("G4NPU_MAX_SLICES")) s.max_slices = std::max(1, atoi(e));
    if (const char * e = getenv("G4NPU_ABSORB")) s.absorb = atoi(e) != 0;
    if (const char * e = getenv("G4NPU_MIF")) s.mif_boost = atol(e);
    if (const char * e = getenv("G4NPU_TPU_HZ")) s.tpu_boost = atol(e);
    if (const char * e = getenv("G4NPU_IDLE_MS")) s.idle_ms = std::max(50, atoi(e));
    if (const char * e = getenv("G4NPU_STATS_FROM")) s.stats_from = atol(e);
    if (const char * e = getenv("G4NPU_UCLAMP")) s.uclamp = std::max(0, std::min(1024, atoi(e)));   // uclamp.min of the NPU driver thread (0 = off)
    if (const char * e = getenv("G4NPU_PIN")) s.pin_cpu = atoi(e);     // core for the thread that drives the NPU (-1: leave alone)
    if (s.pin_cpu == -2) {                                               // default: the fastest core (highest cpuinfo_max_freq)
        long best = 0; s.pin_cpu = -1;
        for (int c = 0; c < 16; ++c) { const long f = atol(read_line(("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/cpufreq/cpuinfo_max_freq").c_str()).c_str()); if (f > best) { best = f; s.pin_cpu = c; } }
    }
    if (const char * e = getenv("G4NPU_ASYNC")) { s.async_mask = atoi(e); s.async = s.async_mask != 0; }
    // bit 0: MUL_MAT groups, bit 1: MoE; 0: one synchronous VII round trip per call
    if (s.no_root && s.experts && (!s.has_fx || (!(s.async_mask & 2) && s.fx.M == 1) || s.max_clients < 1)) { no_npu("the MoE experts: without root they need the fused program (fx in manifest.txt), G4NPU_ASYNC with bit 1 and G4NPU_EXPERT_CLIENTS of at least 1"); s.experts = false; }
    if (s.no_root && s.experts) {                                       // Google's service keeps its own copy of every expert's weights. Short of memory, runs can hang for seconds
        long mb = 0; if (FILE * f = fopen("/proc/meminfo", "r")) { char l[128]; while (fgets(l, sizeof l, f)) if (sscanf(l, "MemAvailable: %ld", &mb) == 1) break; fclose(f); mb /= 1024; }
        const long need = getenv("G4NPU_MIN_FREE_MB") ? atol(getenv("G4NPU_MIN_FREE_MB")) : 6500;
        if (mb && mb < need) GGML_ABORT("g4npu: without root this model needs about %ld MB of free memory, %ld MB are free. Close some apps (or set G4NPU_MIN_FREE_MB).", need, mb);
    }
    if (!(s.async_mask & 2) && s.fx.M == 1) s.max_clients = 0;        // the synchronous expert path runs in the main client
    if (s.no_root) s.mif_boost = s.tpu_boost = 0;                        // sysfs clock floors need root; the service sets the clocks per program
    if (s.mif_boost > 0 && read_line(MIF_MIN).empty()) { GGML_LOG_WARN("g4npu: cannot read %s — memory-clock boost off\n", MIF_MIN); s.mif_boost = 0; }
    if (s.tpu_boost > 0 && read_line(TPU_MIN).empty()) { GGML_LOG_WARN("g4npu: cannot read %s — NPU-clock boost off\n", TPU_MIN); s.tpu_boost = 0; }
    if (s.mif_boost > 0 || s.tpu_boost > 0) {
        {
            atexit(mif_restore_atexit);
            std::thread([] { state & st = S(); for (;;) { std::this_thread::sleep_for(std::chrono::milliseconds(100));
                std::lock_guard<std::mutex> lk(st.mu); if (st.boosted && now_ms() - st.last_use > st.idle_ms) mif_set(false); } }).detach();
        }
    }
    GGML_LOG_INFO("g4npu: Tensor G4 NPU ready (libnpu_g4, raw): %d int4 + %d bf16 FC templates (%s); weights %s%s, clock floors while active: memory %ld kHz, NPU %ld Hz%s\n",
                  n_i4, n_bf, kd.c_str(), s.want == W_I4 ? "int4" : "bf16", s.want == W_I4 ? (s.hr ? " + Hadamard" : " (no rotation)") : "", s.mif_boost, s.tpu_boost, s.experts ? (s.has_fx ? "; MoE experts on the NPU (rotated int4, fused expert program)" : "; MoE experts on the NPU (rotated int4, gate|up + down programs)") : "");
    return true;
}
#ifdef __ANDROID__
// Without root this program restarts itself once for Google's client library and starts helper processes: both happen here, before main (see g4_main_env).
__attribute__((constructor)) void g4npu_env(int, char ** argv) { g4_main_env(argv); }
#endif
bool ready() { static bool ok = init_state(); return ok; }
// the CPU helper for the small steps. Not part of init_state: that can run while llama.cpp is still making its list of devices (reg_get_device_count)
void absorb_init() {
    state & s = S();
    if (s.absorb) {                                              // internal CPU backend for the small ops between NPU calls
        ggml_backend_dev_t cdev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        s.cpu = cdev ? ggml_backend_dev_init(cdev, nullptr) : nullptr;
        if (!s.cpu) { GGML_LOG_WARN("g4npu: no CPU backend for absorb mode — off\n"); s.absorb = false; }
        else {
            s.set_threads = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(cdev), "ggml_backend_set_n_threads");
            if (const char * e = getenv("G4NPU_CPU_THREADS")) s.cpu_threads = std::max(1, atoi(e));
            if (const char * e = getenv("G4NPU_CPU_THREADS_BATCH")) s.cpu_threads_batch = std::max(1, atoi(e));
            if (s.set_threads) s.set_threads(s.cpu, s.cpu_threads); s.cur_threads = s.cpu_threads;
        }
    }
}
bool ready_all() { if (!ready()) return false; static const bool once = (absorb_init(), true); return once; }

const tpl * find_tpl(int N, int K) {          // the wanted kind first, else any; else an int4 template whose N divides N (slices)
    const tpl * other = nullptr, * slice = nullptr;
    for (auto & t : S().tpls) {
        if (t.K != K) continue;
        if (t.N == N) { if (t.kind == S().want) return &t; other = &t; }
        else if (t.kind == W_I4 && N > t.N && N % t.N == 0 && N / t.N <= S().max_slices && (!slice || t.N > slice->N)) slice = &t;
    }
    return other ? other : slice;
}
g4_buf * io_buf(size_t size) {
    state & s = S(); auto it = s.bufs.find(size); if (it != s.bufs.end()) return it->second;
    g4_buf * b = g4_alloc(s.dev, size); GGML_ASSERT(b && "g4npu: I/O buffer allocation failed"); s.bufs[size] = b; return b;
}

// ---------------------------------------------------------------- Hadamard rotation (block, fixed-seed signs)
int hr_block(int K) { int b = 1; while (b * 2 <= K && K % (b * 2) == 0) b *= 2; return b; }
const std::vector<float> & hr_signs(int K) {
    static std::map<int, std::vector<float>> m; auto it = m.find(K); if (it != m.end()) return it->second;
    std::vector<float> d(K); uint32_t x = 0x9E3779B9u ^ (uint32_t) K;
    for (int i = 0; i < K; ++i) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; d[i] = (x & 1) ? 1.f : -1.f; }
    return m[K] = d;
}
void hr_apply(float * v, int K) {             // v <- R v, R = blockdiag(H_B) diag(d) / sqrt(B)
    const std::vector<float> & d = hr_signs(K); const int B = hr_block(K); const float sc = 1.0f / std::sqrt((float) B);
    for (int i = 0; i < K; ++i) v[i] *= d[i];
    for (int b0 = 0; b0 < K; b0 += B) {
        float * u = v + b0;
        for (int h = 1; h < B; h <<= 1) for (int b = 0; b < B; b += 2 * h) for (int j = b; j < b + h; ++j) { float a = u[j], c = u[j + h]; u[j] = a + c; u[j + h] = a - c; }
        for (int i = 0; i < B; ++i) u[i] *= sc;
    }
}
// per-row symmetric int4 [-8, 7] with a clip search on the scale (min squared error)
void quant_row_i4(const float * w, int K, int8_t * q, float * s_out) {
    float amax = 0; for (int k = 0; k < K; ++k) amax = std::max(amax, std::fabs(w[k]));
    if (amax == 0) { memset(q, 0, K); *s_out = 0; return; }
    float best_s = amax / 7.f, best_e = INFINITY;
    for (int c = 0; c < 12; ++c) {
        const float s = (1.0f - 0.03f * c) * amax / 7.f, inv = 1.f / s; float e = 0;
        for (int k = 0; k < K; ++k) { float v = std::nearbyint(w[k] * inv); v = std::max(-8.f, std::min(7.f, v)); float r = w[k] - s * v; e += r * r; }
        if (e < best_e) { best_e = e; best_s = s; }
    }
    const float inv = 1.f / best_s;
    for (int k = 0; k < K; ++k) { float v = std::nearbyint(w[k] * inv); q[k] = (int8_t) std::max(-8.f, std::min(7.f, v)); }
    *s_out = best_s;
}

// ---------------------------------------------------------------- weight packing
// After a weight is packed the backend never reads the source again: hand its pages back (MADV_PAGEOUT; data stays valid).
void release_src(const ggml_tensor * t) {
    static const bool keep = getenv("G4NPU_KEEP_SRC") != nullptr;
    if (keep || !t || !t->data || strstr(t->name, "token_embd")) return;   // tied embedding: GET_ROWS still reads it
    const uintptr_t pg = (uintptr_t) sysconf(_SC_PAGESIZE);
    const uintptr_t a = ((uintptr_t) t->data + pg - 1) & ~(pg - 1), b = ((uintptr_t) t->data + ggml_nbytes(t)) & ~(pg - 1);
    if (b > a) madvise((void *) a, b - a, MADV_PAGEOUT);
}
void moe_evict(moe_client * c);
// The firmware holds ~158 graphs per client: before loading a resident graph, evict LRU expert views to make room.
void ensure_slots(int need) {
    state & s = S();
    moe_client * mc = !s.mcs.empty() && s.mcs[0]->dev == s.dev ? s.mcs[0] : nullptr;   // the experts share the main client
    if (mc) s.tick++;                                                  // between MoE calls every view may go
    while (mc && mc->n_views > 0 && (int) s.views.size() + mc->n_views + s.n_resident + need > 154) moe_evict(mc);
    while (!s.views.empty() && (int) s.views.size() + s.n_resident + need > 154) {
        size_t lru = 0; for (size_t i = 1; i < s.views.size(); ++i) if (s.views[i].used < s.views[lru].used) lru = i;
        const double tu0 = now_ms(); g4_unload(s.dev, s.views[lru].m); s.t_view += now_ms() - tu0; s.views.erase(s.views.begin() + lru);
    }
}
// uclamp.min for the calling thread (sched_setattr, SCHED_FLAG_UTIL_CLAMP_MIN). The NPU driver thread sleeps in poll() most
// of the time, so the governor leaves its core at the minimum clock (X4 at 700 MHz) and the CPU parts (attention over a long
// KV cache, conv, norms) crawl. A utilization floor makes the core clock up only while this thread runs.
struct g4_sched_attr { uint32_t size, sched_policy; uint64_t sched_flags; int32_t sched_nice; uint32_t sched_priority;
                       uint64_t sched_runtime, sched_deadline, sched_period; uint32_t sched_util_min, sched_util_max; };
bool set_uclamp_min(int v) {
    g4_sched_attr a; memset(&a, 0, sizeof a); a.size = sizeof a; a.sched_flags = 0x08 | 0x10 | 0x20; a.sched_util_min = (uint32_t) v;   // KEEP_POLICY|KEEP_PARAMS|UTIL_CLAMP_MIN
    return syscall(SYS_sched_setattr, 0, &a, 0) == 0;
}
inline uint16_t bf16_rne(float f) { uint32_t u; memcpy(&u, &f, 4); return (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16); }
packed * pack(const ggml_tensor * w) {
    state & s = S(); auto it = s.cache.find(w->data); if (it != s.cache.end()) return it->second;
    const int K = (int) w->ne[0], N = (int) w->ne[1]; const tpl * t = find_tpl(N, K); if (!t) return nullptr;
    double a = now_ms(); auto * pk = new packed; pk->t = t;
    std::vector<uint8_t> img(t->img); uint8_t * P = img.data() + t->po;
    std::vector<float> row(K); const auto * tr = ggml_get_type_traits(w->type);
    auto get_row = [&](int n) {
        const char * src = (const char *) w->data + (size_t) n * w->nb[1];
        if (w->type == GGML_TYPE_F32) memcpy(row.data(), src, K * sizeof(float)); else tr->to_float(src, row.data(), K);
    };
    if (t->kind == W_BF16) {
        memset(P, 0, t->ps); uint16_t * P16 = (uint16_t *) P;
        for (int n = 0; n < N; ++n) {
            get_row(n); uint16_t * p = P16 + t->base[n];
            for (int k = 0; k < K; k += 2) { p[(size_t) (k >> 1) * t->S] = bf16_rne(row[k]); if (k + 1 < K) p[(size_t) (k >> 1) * t->S + 1] = bf16_rne(row[k + 1]); }
        }
    } else {
        pk->hr = s.hr; pk->scale.resize(N); std::vector<int8_t> q(K); const int nsl = N / t->N;
        for (int sl = 0; sl < nsl; ++sl) {                          // one program per N-slice of t->N rows
            memset(P, 0x88, t->ps);
            for (int r = 0; r < t->N; ++r) {
                const int n = sl * t->N + r; get_row(n); if (pk->hr) hr_apply(row.data(), K);
                quant_row_i4(row.data(), K, q.data(), &pk->scale[n]);
                const uint32_t b0 = t->base[r]; const uint32_t * off = t->off.data() + (size_t) t->cls[r] * K;
                for (int k = 0; k < K; ++k) {
                    const uint32_t e = b0 + off[k]; const uint8_t u = (uint8_t) (q[k] + 8); uint8_t & by = P[e >> 1];
                    by = (e & 1) ? (uint8_t) ((by & 0x0F) | (u << 4)) : (uint8_t) ((by & 0xF0) | u);
                }
            }
            ensure_slots(1); g4_model * m = g4_load(s.dev, img.data(), img.size());
            if (!m) GGML_ABORT("g4npu: loading %s (slice %d) for %s failed: %s", t->name.c_str(), sl, w->name, g4_last_error(s.dev));
            pk->sl.push_back(m); s.n_resident++;
        }
        pk->m = pk->sl[0];
    }
    if (!pk->m) { ensure_slots(1); pk->m = g4_load(s.dev, img.data(), img.size()); s.n_resident++; }
    if (!pk->m) GGML_ABORT("g4npu: loading %s for %s failed: %s", t->name.c_str(), w->name, g4_last_error(s.dev));
    release_src(w);
    s.cache[w->data] = pk; s.n_packed++; s.t_pack += now_ms() - a;
    G4LOG("packed %s [%d x %d] -> %s%s in %.0f ms\n", w->name, N, K, t->name.c_str(), pk->hr ? " (Hadamard)" : "", now_ms() - a);
    return pk;
}

// ---------------------------------------------------------------- MUL_MAT
void count_token(state & s) { s.n_tok++; if (const int f = g4_clock_mhz(); f > 0) { s.f_sum += f; s.f_n++; } }
void run_mul_mat(ggml_tensor * dst) {
    state & s = S(); const ggml_tensor * w = dst->src[0], * x = dst->src[1];
    packed * p = pack(w); GGML_ASSERT(p && "g4npu: weight not packable");
    const int K = p->t->K, N = p->t->N; const int64_t M = ggml_nrows(x); const bool i4 = p->t->kind == W_I4;
    const int nsl = p->sl.empty() ? 1 : (int) p->sl.size();
    g4_buf * in = io_buf((size_t) K * 4), * out = io_buf((size_t) N * 4);
    for (int64_t r = 0; r < M; ++r) {
        float * xin = (float *) in->host; const float * xr = (const float *) ((const char *) x->data + r * x->nb[1]);
        if (i4 && p->hr) {                                    // rotate in ordinary memory, then one copy into the NPU buffer
            const double th = now_ms(); thread_local std::vector<float> tmp; tmp.assign(xr, xr + K); hr_apply(tmp.data(), K);
            memcpy(xin, tmp.data(), (size_t) K * 4); s.t_hr += now_ms() - th;
        } else memcpy(xin, xr, (size_t) K * 4);
        if (nsl > 1) count_token(s);
        g4_flush(in);
        float * y = (float *) ((char *) dst->data + r * dst->nb[1]);
        for (int sl = 0; sl < nsl; ++sl) {
            double a = now_ms();
            if (g4_run(s.dev, p->sl.empty() ? p->m : p->sl[sl], &in, &out)) GGML_ABORT("g4npu: run %s failed: %s", w->name, g4_last_error(s.dev));
            s.t_npu += now_ms() - a; s.n_calls++;
            g4_invalidate(out); const float * o = (const float *) out->host; float * ys = y + (size_t) sl * N; const float * sc = p->scale.data() + (size_t) sl * N;
            if (i4) for (int n = 0; n < N; ++n) ys[n] = sc[n] * o[n]; else memcpy(ys, o, (size_t) N * 4);
        }
    }
}

// ---------------------------------------------------------------- queued MUL_MAT groups (M = 1)
// The firmware runs a client's commands in order, so independent calls are queued and waited once: every MUL_MAT later in this
// split that reads the same activation (q/k/v, gate/up) and every N-slice (lm_head) goes out together. Results land in the
// weight's private output buffers and are copied to dst only when the graph reaches that node (dst memory may still be in use
// by other tensors before then).
g4_buf * dev_buf(std::map<int, g4_buf *> & m, int bytes) { auto it = m.find(bytes); if (it != m.end()) return it->second; g4_buf * b = g4_alloc(S().dev, bytes); GGML_ASSERT(b); return m[bytes] = b; }
// one queued call per N-slice of p for the TM-row chunk in `in`; outputs in p->outs[slot * slices ...]
void submit_packed(packed * p, g4_buf * in, int slot, std::vector<int64_t> & seqs) {
    state & s = S(); const int nsl = p->sl.empty() ? 1 : (int) p->sl.size();
    while ((int) p->outs.size() < (slot + 1) * nsl) { g4_buf * b = g4_alloc(s.dev, (size_t) p->t->N * 4 * p->t->M); GGML_ASSERT(b); p->outs.push_back(b); }
    for (int sl = 0; sl < nsl; ++sl) {
        g4_buf * o = p->outs[slot * nsl + sl]; const int64_t q = g4_submit_run(s.dev, p->sl.empty() ? p->m : p->sl[sl], &in, &o);
        if (q < 0) GGML_ABORT("g4npu: submit failed: %s", g4_last_error(s.dev));
        seqs.push_back(q); s.n_calls++;
    }
}
// rows r0..r0+nr of the result (chunk outputs in p->outs, rows of TM) -> y (row stride ys floats), scaled
void collect_rows(packed * p, int slot, int nr, float * y, size_t ystride) {
    const int nsl = p->sl.empty() ? 1 : (int) p->sl.size(), N = p->t->N; const bool i4 = p->t->kind == W_I4;
    for (int sl = 0; sl < nsl; ++sl) {
        g4_buf * ob = p->outs[slot * nsl + sl]; g4_invalidate(ob); const float * sc = p->scale.data() + (size_t) sl * N;
        for (int r = 0; r < nr; ++r) {
            float * yr = y + (size_t) r * ystride + (size_t) sl * N;
            memcpy(yr, (const float *) ob->host + (size_t) r * N, (size_t) N * 4);   // in one go: the buffer may be uncached
            if (i4) for (int n = 0; n < N; ++n) yr[n] *= sc[n];
        }
    }
}
// MUL_MAT groups: every MUL_MAT later in this split that reads the same activation (q/k/v, gate/up) goes out with this one,
// TM rows per call (decode: 1 row of a batched program), up to MM_DEPTH chunks in flight: the CPU prepares the next chunk and
// stores the last one while the NPU works. Results for later nodes wait in host staging (p->stage) and are
// copied when the graph reaches them (dst memory may still be in use by other tensors before then).
void run_mm_group(ggml_cgraph * g, int i) {
    state & s = S(); ggml_tensor * node = g->nodes[i]; const ggml_tensor * x = node->src[1]; const int K = (int) x->ne[0], M = (int) ggml_nrows(x);
    std::vector<std::pair<ggml_tensor *, packed *>> grp; grp.push_back({node, pack(node->src[0])}); GGML_ASSERT(grp[0].second);
    for (int j = i + 1; j < g->n_nodes && j <= i + 64; ++j) {
        ggml_tensor * n2 = g->nodes[j];
        if (n2->op == GGML_OP_MUL_MAT && n2->src[1] == x && (n2->flags & GGML_TENSOR_FLAG_COMPUTE) && !s.ready.count(n2)) {
            packed * p2 = pack(n2->src[0]); if (p2 && p2->t->M == grp[0].second->t->M) grp.push_back({n2, p2});
        }
    }
    const int TM = grp[0].second->t->M;
    for (size_t k = 1; k < grp.size(); ++k) grp[k].second->stage.resize((size_t) M * grp[k].first->ne[0]);
    thread_local std::vector<float> tmp;
    std::vector<int64_t> seqs[MM_DEPTH];
    auto finish = [&](int c) {                                    // wait for chunk c and store its rows
        const int slot = c % MM_DEPTH, r0 = c * TM, nr = std::min(TM, M - r0); const double a = now_ms();
        for (int64_t q : seqs[slot]) if (g4_wait(s.dev, q)) GGML_ABORT("g4npu: run failed: %s", g4_last_error(s.dev));
        s.t_npu += now_ms() - a; s.n_groups++; seqs[slot].clear();
        for (size_t k = 0; k < grp.size(); ++k) {
            ggml_tensor * d = grp[k].first; packed * p = grp[k].second;
            if (k == 0) collect_rows(p, slot, nr, (float *) ((char *) d->data + (size_t) r0 * d->nb[1]), d->nb[1] / 4);
            else collect_rows(p, slot, nr, p->stage.data() + (size_t) r0 * d->ne[0], (size_t) d->ne[0]);
        }
    };
    const int nc = (M + TM - 1) / TM;
    for (int c = 0; c < nc; ++c) {
        if (c >= MM_DEPTH) finish(c - MM_DEPTH);
        const int slot = c % MM_DEPTH, r0 = c * TM, nr = std::min(TM, M - r0);
        g4_buf * in_r = nullptr, * in_p = nullptr;
        for (auto & m : grp) {
            packed * p = m.second; const bool rot = p->t->kind == W_I4 && p->hr;
            g4_buf *& in = rot ? in_r : in_p;
            if (!in) {
                in = dev_buf(rot ? s.in_rot[slot] : s.in_plain[slot], K * 4 * TM); float * h = (float *) in->host; const double th = now_ms();
                for (int r = 0; r < nr; ++r) {
                    const float * xr = (const float *) ((const char *) x->data + (size_t) (r0 + r) * x->nb[1]);
                    if (rot) { tmp.assign(xr, xr + K); hr_apply(tmp.data(), K); memcpy(h + (size_t) r * K, tmp.data(), (size_t) K * 4); }
                    else memcpy(h + (size_t) r * K, xr, (size_t) K * 4);
                }
                if (nr < TM) memset(h + (size_t) nr * K, 0, (size_t) (TM - nr) * K * 4);
                s.t_hr += now_ms() - th; g4_flush(in);
            }
            submit_packed(p, in, slot, seqs[slot]);
        }
    }
    for (int c = std::max(0, nc - MM_DEPTH); c < nc; ++c) finish(c);
    if (grp[0].second->sl.size() > 1) count_token(s);
    for (size_t k = 1; k < grp.size(); ++k) s.ready[grp[k].first] = grp[k].second;
}
void collect_packed(ggml_tensor * dst, packed * p) {         // a node computed ahead by run_mm_group: staging -> dst
    const int64_t M = ggml_nrows(dst), N = dst->ne[0];
    for (int64_t r = 0; r < M; ++r) memcpy((char *) dst->data + r * dst->nb[1], p->stage.data() + r * N, (size_t) N * 4);
}

bool is_weight(const ggml_tensor * t) { return t && t->buffer && ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS; }
// ---------------------------------------------------------------- MoE experts (rotated per-channel Q4_0)
// Expert weights live in per-expert params buffers; the NPU runs them through "views" of one loaded template per shape
// (g4_load_view: same program, params segment from that buffer, no copy). The firmware holds ~158 graphs per client, so
// views are kept in an LRU (G4NPU_MAX_VIEWS, default 80) and unloaded (VII type 4) when evicted.
// The rows are packed in ordinary memory and copied once: int4 packing reads back every byte it writes, and an NPU buffer
// can be write-combined (the mainline accel driver's are), where a read takes ~100x longer.
g4_buf * pack_i4_param(const tpl * t, const std::function<void(int, int8_t *, float *)> & row, std::vector<float> & scale) {
    // mapped like I/O (36-bit window, flags 0xc): the 32-bit program window holds only ~2.7 GB and all experts are ~4.2 GB
    state & s = S(); const int N = t->N, K = t->K; g4_buf * b = g4_alloc(s.dev, t->ps);
    if (!b) GGML_ABORT("g4npu: params buffer (%zu B) allocation failed: %s", t->ps, g4_last_error(s.dev));
    std::vector<uint8_t> P(t->ps, 0x88); scale.resize(N); std::vector<int8_t> q(K);
    for (int n = 0; n < N; ++n) {
        row(n, q.data(), &scale[n]);
        const uint32_t b0 = t->base[n]; const uint32_t * off = t->off.data() + (size_t) t->cls[n] * K;
        for (int k = 0; k < K; ++k) { const uint32_t e = b0 + off[k]; const uint8_t u = (uint8_t) (q[k] + 8); uint8_t & by = P[e >> 1]; by = (e & 1) ? (uint8_t) ((by & 0x0F) | (u << 4)) : (uint8_t) ((by & 0xF0) | u); }
    }
    memcpy(b->host, P.data(), P.size()); g4_flush(b); return b;
}
g4_model * get_view(uint64_t key, g4_model * base, g4_buf * params) {        // LRU of loaded views
    state & s = S(); s.tick++;
    for (auto & v : s.views) if (v.key == key) { v.used = s.tick; s.v_hit++; return v.m; }
    s.v_miss++;
    const int cap = std::max(4, std::min(s.max_views, 154 - s.n_resident - 3));   // firmware holds ~158 graphs per client
    while ((int) s.views.size() >= cap) {
        size_t lru = 0; for (size_t i = 1; i < s.views.size(); ++i) if (s.views[i].used < s.views[lru].used) lru = i;
        const double tu0 = now_ms(); g4_unload(s.dev, s.views[lru].m); s.t_view += now_ms() - tu0; s.views.erase(s.views.begin() + lru);
    }
    const double tv0 = now_ms(); g4_model * m = g4_load_view(s.dev, base, params); s.t_view += now_ms() - tv0;
    if (!m) GGML_ABORT("g4npu: expert view load failed: %s", g4_last_error(s.dev));
    s.views.push_back({key, m, s.tick}); return m;
}
// one Q4_0 row (K elements) -> int4 values + its single scale; aborts if the row's block scales differ (not per-channel)
void q40_row(const ggml_tensor * w, int e, int n, int K, int8_t * q, float * sc) {
    const block_q4_0 * b = (const block_q4_0 *) ((const char *) w->data + (size_t) e * w->nb[2] + (size_t) n * w->nb[1]);
    const ggml_fp16_t d0 = b[0].d;
    for (int j = 0; j < K / QK4_0; ++j) {
        if (b[j].d != d0) GGML_ABORT("g4npu: %s expert %d row %d is not per-channel Q4_0 — use the rotated per-channel export", w->name, e, n);
        for (int i = 0; i < QK4_0 / 2; ++i) { q[j * QK4_0 + i] = (int8_t) ((b[j].qs[i] & 0x0F) - 8); q[j * QK4_0 + i + QK4_0 / 2] = (int8_t) ((b[j].qs[i] >> 4) - 8); }
    }
    *sc = GGML_FP16_TO_FP32(d0);
}
// The client for the next expert layer: a new one while G4NPU_EXPERT_CLIENTS and the driver allow, else the one with the
// fewest layers. With none to be had, the experts share the main client, next to the resident graphs.
moe_client * moe_client_get() {
    state & s = S();
    if ((int) s.mcs.size() < s.max_clients) {
        auto * c = new moe_client; c->dev = g4_open();
        if (c->dev && (c->base = g4_load(c->dev, s.fx.img.data(), s.fx.img.size()))) { s.mcs.push_back(c); return c; }
        if (c->dev) g4_close(c->dev);
        delete c; s.max_clients = (int) s.mcs.size();
        GGML_LOG_WARN("g4npu: only %d NPU clients for the experts\n", s.max_clients);
    }
    if (s.mcs.empty()) {
        ensure_slots(1); s.base_fx = g4_load(s.dev, s.fx.img.data(), s.fx.img.size()); s.n_resident++;
        if (!s.base_fx) GGML_ABORT("g4npu: loading %s failed: %s", s.fx.name.c_str(), g4_last_error(s.dev));
        auto * c = new moe_client; c->dev = s.dev; c->base = s.base_fx; s.mcs.push_back(c); s.max_clients = 1;
    }
    moe_client * best = s.mcs[0]; for (auto * c : s.mcs) if (c->layers.size() < best->layers.size()) best = c;
    return best;
}
// unload the client's least recently used view that this call (tick) does not need
void moe_evict(moe_client * c) {
    state & s = S(); packed_moe * lp = nullptr; size_t le = 0;
    for (auto * p : c->layers) for (size_t e = 0; e < p->vm.size(); ++e) if (p->vm[e] && p->used[e] != s.tick && (!lp || p->used[e] < lp->used[le])) { lp = p; le = e; }
    if (!lp) GGML_ABORT("g4npu: more experts in one call than the firmware holds");
    if (g4_submit_unload(c->dev, lp->vm[le]) < 0) GGML_ABORT("g4npu: expert unload failed: %s", g4_last_error(c->dev));
    lp->vm[le] = nullptr; c->n_views--;
}
packed_moe * pack_moe(const ggml_tensor * gate, const ggml_tensor * up, const ggml_tensor * down) {
    state & s = S(); auto it = s.moe_cache.find(down->data); if (it != s.moe_cache.end()) return it->second;
    double a = now_ms(); auto * p = new packed_moe; const int E = (int) down->ne[2]; p->id = s.n_moe++;
    if (!s.base_gu && !s.has_fx) {
        s.base_gu = g4_load(s.dev, s.t_gu->img.data(), s.t_gu->img.size()); s.base_dn = g4_load(s.dev, s.t_dn->img.data(), s.t_dn->img.size());
        if (!s.base_gu || !s.base_dn) GGML_ABORT("g4npu: loading expert base templates failed: %s", g4_last_error(s.dev));
    }
    if (s.has_fx) {                                                  // fused: one params buffer per expert
        moe_client * mc = moe_client_get(); p->mc = mc; mc->layers.push_back(p); p->vm.assign(E, nullptr); p->used.assign(E, 0);
        std::vector<int8_t> q(2048); std::vector<float> sc; std::vector<uint8_t> img(s.fx.ps);   // packed here, see pack_i4_param
        g4_buf * pb[2] = {nullptr, nullptr}; int64_t pl[2] = {-1, -1};   // no root: two buffers in turn, one is packed while the other is loaded
        auto loaded = [&](int e) { const int w = e & 1; if (pl[w] >= 0 && g4_finish_load(mc->dev, p->vm[e], pl[w])) GGML_ABORT("g4npu: expert load failed: %s", g4_last_error(mc->dev)); pl[w] = -1; };
        if (s.no_root && mc->n_views + E > 148) GGML_ABORT("g4npu: %d experts for one helper process; raise G4NPU_EXPERT_CLIENTS", mc->n_views + E);
        for (int e = 0; e < E; ++e) {
            if (s.no_root && e >= 2) loaded(e - 2);
            g4_buf * b = s.no_root && pb[e & 1] ? pb[e & 1] : g4_alloc(mc->dev, s.fx.ps); if (s.no_root) pb[e & 1] = b; if (!b) GGML_ABORT("g4npu: fused params buffer allocation failed: %s", g4_last_error(mc->dev));
            uint8_t * P = img.data(); memcpy(P, s.fx.img.data() + s.fx.po, s.fx.ps);   // keeps the constant H256 block
            auto put_i4 = [&](const tpl * t, size_t off, const std::function<void(int, int8_t *, float *)> & row, size_t soff) {
                uint8_t * Q = P + off; memset(Q, 0x88, t->ps); uint16_t * S16 = (uint16_t *) (P + soff);
                for (int n = 0; n < t->N; ++n) {
                    float scl; row(n, q.data(), &scl); S16[n] = bf16_rne(scl);
                    const uint32_t b0 = t->base[n]; const uint32_t * offk = t->off.data() + (size_t) t->cls[n] * t->K;
                    for (int k = 0; k < t->K; ++k) { const uint32_t el = b0 + offk[k]; const uint8_t u = (uint8_t) (q[k] + 8); uint8_t & by = Q[el >> 1]; by = (el & 1) ? (uint8_t) ((by & 0x0F) | (u << 4)) : (uint8_t) ((by & 0xF0) | u); }
                }
            };
            put_i4(s.t_gu, s.fx_off[0], [&](int n, int8_t * qq, float * scl) { if (n < 1792) q40_row(gate, e, n, 2048, qq, scl); else q40_row(up, e, n - 1792, 2048, qq, scl); }, s.fx_off[1]);
            put_i4(s.t_dn, s.fx_off[2], [&](int n, int8_t * qq, float * scl) { q40_row(down, e, n, 1792, qq, scl); }, s.fx_off[3]);
            memcpy(b->host, P, s.fx.ps); g4_flush(b); p->fx.push_back(b);
            if (s.no_root) { if ((pl[e & 1] = g4_submit_load_view(mc->dev, mc->base, b, &p->vm[e])) < 0) GGML_ABORT("g4npu: expert load failed: %s", g4_last_error(mc->dev)); p->fx[e] = nullptr; mc->n_views++; }
        }
        if (s.no_root) { for (int e = std::max(0, E - 2); e < E; ++e) loaded(e); for (g4_buf * b : pb) g4_buf_free(mc->dev, b); }
        release_src(gate); release_src(up); release_src(down);
        s.moe_cache[down->data] = p; s.t_pack += now_ms() - a;
        G4LOG("packed %s: %d experts into fused-expert params buffers in %.0f ms\n", down->name, E, now_ms() - a);
        return p;
    }
    p->s_gu.resize(E); p->s_dn.resize(E);
    for (int e = 0; e < E; ++e) {
        p->gu.push_back(pack_i4_param(s.t_gu, [&](int n, int8_t * q, float * sc) { if (n < 1792) q40_row(gate, e, n, 2048, q, sc); else q40_row(up, e, n - 1792, 2048, q, sc); }, p->s_gu[e]));
        p->dn.push_back(pack_i4_param(s.t_dn, [&](int n, int8_t * q, float * sc) { q40_row(down, e, n, 1792, q, sc); }, p->s_dn[e]));
    }
    release_src(gate); release_src(up); release_src(down);
    s.moe_cache[down->data] = p; s.t_pack += now_ms() - a;
    G4LOG("packed %s: %d experts into NPU params buffers in %.0f ms\n", down->name, E, now_ms() - a);
    return p;
}
void fwht_blocks(float * v, int n, int B, float sc) {
    for (int b0 = 0; b0 < n; b0 += B) { float * u = v + b0;
        for (int h = 1; h < B; h <<= 1) for (int b = 0; b < B; b += 2 * h) for (int j = b; j < b + h; ++j) { float x = u[j], y = u[j + h]; u[j] = x + y; u[j + h] = x - y; }
        for (int i = 0; i < B; ++i) u[i] *= sc; }
}
bool is_exps(const ggml_tensor * w, const char * kind) { return w && strstr(w->name, kind) && strstr(w->name, "_exps"); }
// Batched fused experts (fused program with TM rows): per layer, every (token, slot) routed to expert e is gathered into TM-row
// chunks; views not loaded yet are (queued), all chunks run (queued, one wait), and the views stay for the next tokens.
// Decode (T = 1) is the same code with one row per expert.
void run_moe_batched(ggml_tensor * dst, packed_moe * p) {
    state & s = S(); const ggml_tensor * glu = dst->src[1], * ids = dst->src[2]; const ggml_tensor * xin = glu->src[0]->src[1];
    const int D = 2048, n_used = (int) ids->ne[0], T = (int) ids->ne[1], E = (int) dst->src[0]->ne[2], TM = s.fx.M; moe_client * mc = p->mc; g4_dev * dev = mc->dev;
    thread_local std::vector<float> xr; xr.resize((size_t) T * D);
    const double th = now_ms(); const float sc = 1.0f / std::sqrt((float) D);
    for (int t = 0; t < T; ++t) {
        const float * x = (const float *) ((const char *) xin->data + t * xin->nb[2]); float * v = xr.data() + (size_t) t * D;
        for (int i = 0; i < D; ++i) v[i] = x[i] * s.d1[i];
        fwht_blocks(v, D, D, sc);                                     // x' = H2048 (d1 . x) / sqrt(2048)
    }
    s.t_hr += now_ms() - th;
    thread_local std::vector<std::vector<std::pair<int, int>>> lst; lst.assign(E, {});
    for (int t = 0; t < T; ++t) for (int j = 0; j < n_used; ++j) {
        const int e = *(const int32_t *) ((const char *) ids->data + t * ids->nb[1] + j * ids->nb[0]);
        float * y = (float *) ((char *) dst->data + t * dst->nb[2] + j * dst->nb[1]);
        if (e < 0 || e >= E) memset(y, 0, D * 4); else lst[e].push_back({t, j});
    }
    struct job { int e, c0, n; int64_t rs; };
    thread_local std::vector<job> jobs; jobs.clear();
    for (int e = 0; e < E; ++e) for (int c0 = 0; c0 < (int) lst[e].size(); c0 += TM) jobs.push_back({e, c0, std::min(TM, (int) lst[e].size() - c0), -1});
    // Buffer pair of each job. Without root every (expert, chunk) keeps its own for the first chunks, so an expert's program keeps meeting the same
    // buffers and the service has nothing to re-attach; later chunks (long prompts) share a pool. Pairs are made when first used.
    thread_local std::vector<int> bi; bi.resize(jobs.size()); constexpr int OWN = 3; int pool = E * OWN;
    for (size_t k = 0; k < jobs.size(); ++k) { const int c = jobs[k].c0 / TM; bi[k] = !s.no_root ? (int) k : c < OWN ? jobs[k].e + E * c : pool++; }
    for (int k : bi) {
        if ((int) mc->in.size() <= k) { mc->in.resize(k + 1, nullptr); mc->out.resize(k + 1, nullptr); }
        if (!mc->in[k]) { mc->in[k] = g4_alloc(dev, (size_t) TM * D * 4); mc->out[k] = g4_alloc(dev, (size_t) TM * D * 4); GGML_ASSERT(mc->in[k] && mc->out[k]); memset(mc->in[k]->host, 0, (size_t) TM * D * 4); }
    }
    const double tv0 = now_ms();
    const int cap = dev == s.dev ? 154 - s.n_resident - (int) s.views.size() : 153;   // firmware holds ~158 graphs per client
    std::vector<int64_t> ls(E, -1); s.tick++;
    for (int e = 0; e < E; ++e) if (!lst[e].empty()) p->used[e] = s.tick;
    for (int e = 0; e < E; ++e) if (!lst[e].empty()) {
        if (p->vm[e]) { s.v_hit++; continue; }
        while (mc->n_views >= cap) moe_evict(mc);
        if ((ls[e] = g4_submit_load_view(dev, mc->base, p->fx[e], &p->vm[e])) < 0) GGML_ABORT("g4npu: expert view submit failed: %s", g4_last_error(dev));
        mc->n_views++; s.v_miss++;
    }
    s.t_view += now_ms() - tv0;
    for (size_t k = 0; k < jobs.size(); ++k) {                         // each chunk goes out as soon as its rows are gathered
        job & jb = jobs[k]; g4_buf * in = mc->in[bi[k]], * out = mc->out[bi[k]]; float * h = (float *) in->host;
        for (int r = 0; r < jb.n; ++r) memcpy(h + (size_t) r * D, xr.data() + (size_t) lst[jb.e][jb.c0 + r].first * D, (size_t) D * 4);
        if (jb.n < TM) memset(h + (size_t) jb.n * D, 0, (size_t) (TM - jb.n) * D * 4);
        g4_flush(in);
        if (ls[jb.e] >= 0) {
            const double tl = now_ms(); if (g4_finish_load(dev, p->vm[jb.e], ls[jb.e])) GGML_ABORT("g4npu: expert view load failed: %s", g4_last_error(dev));
            ls[jb.e] = -1; s.t_view += now_ms() - tl;
        }
        if ((jb.rs = g4_submit_run(dev, p->vm[jb.e], &in, &out)) < 0) GGML_ABORT("g4npu: expert submit failed: %s", g4_last_error(dev));
        s.n_calls++;
    }
    for (size_t k = 0; k < jobs.size(); ++k) {                         // store each chunk while the later ones run
        const job & jb = jobs[k]; const double tr = now_ms();
        if (g4_wait(dev, jb.rs)) GGML_ABORT("g4npu: expert run failed: %s", g4_last_error(dev));
        s.t_npu += now_ms() - tr; g4_invalidate(mc->out[bi[k]]); const float * o = (const float *) mc->out[bi[k]]->host;
        for (int r = 0; r < jb.n; ++r) { const auto & tj = lst[jb.e][jb.c0 + r]; memcpy((char *) dst->data + tj.first * dst->nb[2] + tj.second * dst->nb[1], o + (size_t) r * D, (size_t) D * 4); }
    }
}
void run_moe(ggml_tensor * dst) {
    state & s = S(); const ggml_tensor * down = dst->src[0], * glu = dst->src[1], * ids = dst->src[2];
    const ggml_tensor * gmm = glu->src[0], * umm = glu->src[1]; const ggml_tensor * gate = gmm->src[0], * up = umm->src[0], * xin = gmm->src[1];
    packed_moe * p = pack_moe(gate, up, down);
    if (s.has_fx && (s.fx.M > 1 || (s.async_mask & 2))) { run_moe_batched(dst, p); return; }
    const int D = 2048, F = 1792, n_used = (int) ids->ne[0], T = (int) ids->ne[1], E = (int) down->ne[2];
    GGML_ASSERT(xin->ne[0] == D && dst->ne[0] == D);
    g4_buf * in_gu = io_buf((size_t) D * 4), * out_gu = io_buf((size_t) 2 * F * 4), * in_dn = io_buf((size_t) F * 4), * out_dn = io_buf((size_t) D * 4);
    std::vector<float> xr(D), h(F);
    for (int t = 0; t < T; ++t) {
        const float * x = (const float *) ((const char *) xin->data + t * xin->nb[2]);
        const double th = now_ms(); for (int i = 0; i < D; ++i) xr[i] = x[i] * s.d1[i];
        fwht_blocks(xr.data(), D, D, 1.0f / std::sqrt((float) D)); s.t_hr += now_ms() - th;                   // x' = H2048 (d1 . x) / sqrt(2048)
        for (int j = 0; j < n_used; ++j) {
            const int e = *(const int32_t *) ((const char *) ids->data + t * ids->nb[1] + j * ids->nb[0]);
            float * y = (float *) ((char *) dst->data + t * dst->nb[2] + j * dst->nb[1]);
            if (e < 0 || e >= E) { memset(y, 0, D * 4); continue; }
            if (s.has_fx && !(s.async_mask & 2)) {                                  // one call: gate|up, scales, silu*up, H256/16, down, scales
                memcpy(in_gu->host, xr.data(), D * 4); g4_flush(in_gu);
                g4_model * vfx = get_view(((uint64_t) p->id << 16) | (uint64_t) e, p->mc->base, p->fx[e]);
                double a0 = now_ms();
                if (g4_run(s.dev, vfx, &in_gu, &out_dn)) GGML_ABORT("g4npu: fused expert run failed: %s", g4_last_error(s.dev));
                s.t_npu += now_ms() - a0; s.n_calls++;
                g4_invalidate(out_dn); memcpy(y, out_dn->host, D * 4); continue;
            }
            memcpy(in_gu->host, xr.data(), D * 4); g4_flush(in_gu);
            double a = now_ms();
            g4_model * vgu = get_view(((uint64_t) p->id << 16) | ((uint64_t) e << 1), s.base_gu, p->gu[e]);
            if (g4_run(s.dev, vgu, &in_gu, &out_gu)) GGML_ABORT("g4npu: expert gate|up run failed: %s", g4_last_error(s.dev));
            s.t_npu += now_ms() - a; s.n_calls++;
            g4_invalidate(out_gu); const float * o = (const float *) out_gu->host; const float * sg = p->s_gu[e].data();
            for (int i = 0; i < F; ++i) { const float g = sg[i] * o[i], u = sg[F + i] * o[F + i]; h[i] = g / (1.0f + std::exp(-g)) * u; }
            fwht_blocks(h.data(), F, 256, 1.0f / 16.0f);                              // blockdiag(H256) h / 16
            memcpy(in_dn->host, h.data(), F * 4); g4_flush(in_dn);
            a = now_ms();
            g4_model * vdn = get_view(((uint64_t) p->id << 16) | ((uint64_t) e << 1) | 1, s.base_dn, p->dn[e]);
            if (g4_run(s.dev, vdn, &in_dn, &out_dn)) GGML_ABORT("g4npu: expert down run failed: %s", g4_last_error(s.dev));
            s.t_npu += now_ms() - a; s.n_calls++;
            g4_invalidate(out_dn); const float * od = (const float *) out_dn->host; const float * sd = p->s_dn[e].data();
            for (int i = 0; i < D; ++i) y[i] = sd[i] * od[i];
        }
    }
}
bool moe_expert_ok(const ggml_tensor * mm) { return mm && mm->op == GGML_OP_MUL_MAT_ID && mm->src[0] && mm->src[0]->type == GGML_TYPE_Q4_0 && is_weight(mm->src[0]); }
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

// ---------------------------------------------------------------- op support
bool supports_mul_mat(const ggml_tensor * op) {
    const ggml_tensor * w = op->src[0], * x = op->src[1];
    if (!is_weight(w) || w->ne[2] != 1 || w->ne[3] != 1 || !ggml_is_contiguous(w)) return false;
    if (x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || op->type != GGML_TYPE_F32) return false;
    if (w->type != GGML_TYPE_F32 && !ggml_get_type_traits(w->type)->to_float) return false;
    if (!find_tpl((int) w->ne[1], (int) w->ne[0])) return false;
    if (ggml_nrows(x) > S().max_m) {
        // a batch (warm-up, prompt) runs on the CPU (G4NPU_MAX_M), but pack the weight now: otherwise its NPU copy is built (seconds) on the
        // first single-token decode and lands in the generation time
        static const bool prepack = !getenv("G4NPU_PREPACK") || atoi(getenv("G4NPU_PREPACK")) != 0;
        if (prepack && w->data) { std::lock_guard<std::mutex> lk(S().mu); pack(w); }
        return false;
    }
    return true;
}

// ---------------------------------------------------------------- attention on the NPU (single-token decode)
int kv_layer(const ggml_tensor * t, char kind) {          // KV cache tensor behind a view: "cache_k_l<il>" / "cache_v_l<il>"
    while (t && t->view_src) t = t->view_src;
    char k = 0; int il = -1; if (t && sscanf(t->name, "cache_%c_l%d", &k, &il) == 2 && k == kind) return il; return -1;
}
bool is_turbo(ggml_type t) { const char * n = ggml_type_name(t); return n && strstr(n, "turbo"); }
g4_buf view_of(const g4_buf * b, size_t off, size_t len) { g4_buf v; if (g4_view(S().dev, b, off, len, &v)) GGML_ABORT("g4npu: %s", g4_last_error(S().dev)); return v; }
// one row (8 heads x 64, f32) into cell `cell` of layer il's mirror (K or V half), allocating segments as the context grows
void kv_mirror_put(state::kv_mirror & m, bool is_k, int64_t cell, const float * row) {
    state & s = S(); const int SEG = s.attn_seg; const size_t hb = (size_t) SEG * 64 * 2;
    const int sg = (int) (cell / SEG), r = (int) (cell % SEG);
    while ((int) m.seg.size() <= sg) {
        g4_buf * b = g4_alloc_uncached(s.dev, 16 * hb);                                  // K 8 heads + V 8 heads
        if (!b) GGML_ABORT("g4npu: KV segment allocation (%zu B) failed: %s", 16 * hb, g4_last_error(s.dev));
        m.seg.push_back(b);
    }
    if ((int64_t) m.written.size() <= cell) m.written.resize((size_t) cell + 1 + SEG, 0);
    char * base = (char *) m.seg[sg]->host + (is_k ? 0 : 8 * hb);
    for (int h = 0; h < 8; ++h) {
        __fp16 * d = (__fp16 *) (base + h * hb + (size_t) r * 128); const float * x = row + h * 64;
        for (int j = 0; j < 64; ++j) d[j] = (__fp16) x[j];
    }
    m.written[cell] |= is_k ? 1 : 2;
}
// SET_ROWS into a KV cache: mirror the rows (f32 -> f16) into the NPU K/V segments
void kv_mirror_rows(const ggml_tensor * node) {
    state & s = S(); const int ik = kv_layer(node, 'k'), iv = ik < 0 ? kv_layer(node, 'v') : -1, il = ik >= 0 ? ik : iv; if (il < 0) return;
    auto & m = s.kvm[il]; const ggml_tensor * src = node->src[0], * idx = node->src[1];
    if (m.bad) return;
    if (src->type != GGML_TYPE_F32 || src->ne[0] != 512 || (idx->type != GGML_TYPE_I64 && idx->type != GGML_TYPE_I32)) { m.bad = true; return; }
    for (int64_t t = 0; t < src->ne[1]; ++t) {
        const char * ip = (const char *) idx->data + t * idx->nb[0];
        const int64_t cell = idx->type == GGML_TYPE_I64 ? *(const int64_t *) ip : *(const int32_t *) ip;
        kv_mirror_put(m, ik >= 0, cell, (const float *) ((const char *) src->data + t * src->nb[1]));
    }
}
// llama's KV state restore (prompt cache / slot restore) writes cells outside the graph. The mirror has to re-copy them from
// llama's cache tensors (any type with a to_float: f16, q8_0, ...). llama_kv_cache::state_read_data reports the cells via the
// registry, but llama.cpp's readers may queue the tensor data and write it only when the reader is destroyed
// (llama_io_read_host), i.e. after this call. So only note the cells here; kv_resync copies them when the next graph starts.
struct kv_pending { const ggml_tensor * k, * v; std::vector<int64_t> cells; };
std::vector<kv_pending> & kv_pend() { static std::vector<kv_pending> p; return p; }
extern "C" void ggml_backend_g4npu_kv_restored(const ggml_tensor * k, const ggml_tensor * v, const int64_t * cells, int64_t n) {
    state & s = S(); if (!s.attn_on || !s.dev || n <= 0) return;
    std::lock_guard<std::mutex> lk(s.mu);
    kv_pend().push_back({k, v, std::vector<int64_t>(cells, cells + n)});
}
void kv_resync() {                                                   // s.mu is held
    state & s = S(); auto & pend = kv_pend(); if (pend.empty()) return;
    const double t0 = now_ms(); std::vector<float> row(512);
    for (const auto & p : pend) {
        for (int kv = 0; kv < 2; ++kv) {
            const ggml_tensor * t = kv == 0 ? p.k : p.v; if (!t || !t->data) continue;
            const int il = kv_layer(t, kv == 0 ? 'k' : 'v'); if (il < 0) continue;
            auto & m = s.kvm[il];
            const auto * tr = ggml_get_type_traits(t->type);
            if (t->ne[0] != 512 || is_turbo(t->type) || (t->type != GGML_TYPE_F32 && !tr->to_float)) { m.bad = true; continue; }
            for (int64_t c : p.cells) {
                const char * src = (const char *) t->data + c * t->nb[1];
                if (t->type == GGML_TYPE_F32) memcpy(row.data(), src, 512 * 4); else tr->to_float(src, row.data(), 512);
                kv_mirror_put(m, kv == 0, c, row.data());
            }
        }
        s.n_resync += (long) p.cells.size();
    }
    pend.clear(); s.t_resync += now_ms() - t0;
}
// why the NPU cannot do this attention, nullptr = it can. Asked while llama.cpp plans a graph, so a stop comes at start
const char * attn_why(const ggml_tensor * node) {
    const state & s = S(); const ggml_tensor * q = node->src[0], * k = node->src[1], * v = node->src[2], * m = node->src[3]; float p[3]; memcpy(p, node->op_params, sizeof p);
    if (s.aps.empty()) return "no attention programs (attn lines) in manifest.txt";
    if (!s.attn_on) return "G4NPU_ATTN=0";
    if (!s.absorb) return "it needs G4NPU_ABSORB=1";
    if (is_turbo(k->type) || is_turbo(v->type)) return "a turbo KV cache rotates q, k and v in the graph, use -ctk / -ctv f16 or q8_0";
    if (q->ne[0] != 64 || q->ne[2] != 32 || q->ne[3] != 1 || k->ne[0] != 64 || k->ne[2] != 8 || v->ne[0] != 64) return "the programs are for 32 heads of 64 with 8 K/V heads";
    if (q->type != GGML_TYPE_F32 || node->type != GGML_TYPE_F32 || (m && m->type != GGML_TYPE_F16)) return "its input, output or mask has another type";
    if (node->src[4] || p[1] != 0.0f || p[2] != 0.0f) return "sinks, ALiBi and softcap are not supported";
    if (kv_layer(k, 'k') < 0 || kv_layer(v, 'v') != kv_layer(k, 'k')) return "K and V do not come from the chat memory";
    if (q->ne[1] > 1 && s.aps16.empty()) return "no programs for prompts (attn16 lines) in manifest.txt";
    return nullptr;
}
// FLASH_ATTN_EXT for one token from the mirror: chunk programs per segment (queued), log-sum-exp merge. false = run on the CPU.
bool attn_npu(ggml_tensor * node) {
    state & s = S(); const ggml_tensor * q = node->src[0], * k = node->src[1], * v = node->src[2], * mask = node->src[3];
    float prm[3]; memcpy(prm, node->op_params, sizeof prm);
    if (node->src[4] || prm[1] != 0.0f || prm[2] != 0.0f || q->type != GGML_TYPE_F32 || node->type != GGML_TYPE_F32) return false;
    if (q->ne[0] != 64 || q->ne[1] != 1 || q->ne[2] != 32 || q->ne[3] != 1 || k->ne[0] != 64 || k->ne[2] != 8 || v->ne[0] != 64) return false;
    if (is_turbo(k->type) || is_turbo(v->type)) {
        return false;                                                              // attn_why() has said it
    }
    const int il = kv_layer(k, 'k'); if (il < 0 || kv_layer(v, 'v') != il) return false;
    auto it = s.kvm.find(il); if (it == s.kvm.end() || it->second.bad) return false; auto & m = it->second;
    const int64_t n_kv = k->ne[1]; const int SEG = s.attn_seg;
    if (mask && (mask->type != GGML_TYPE_F16 || mask->ne[0] < n_kv)) return false;
    const ggml_fp16_t * mrow = mask ? (const ggml_fp16_t *) mask->data : nullptr;
    for (int64_t c = 0; c < n_kv; ++c) {                                            // every visible cell must be mirrored
        const float mv = mrow ? GGML_FP16_TO_FP32(mrow[c]) : 0.0f; if (std::isinf(mv) && mv < 0) continue;
        if (c >= (int64_t) m.written.size() || m.written[c] != 3) { s.n_attn_cpu++; return false; }
    }
    const double t0 = now_ms();
    if (!s.at_q) { s.at_q = g4_alloc_uncached(s.dev, 8 * 4 * 64 * 4); GGML_ASSERT(s.at_q); }   // uncached: no flush
    float * qh = (float *) s.at_q->host;
    for (int hq = 0; hq < 32; ++hq) for (int d = 0; d < 64; ++d) qh[hq * 64 + d] = prm[0] * *(const float *) ((const char *) q->data + d * q->nb[0] + hq * q->nb[2]);
                                                                                  // [8][4][64]: q head hq = 4 * kvhead + r
    const int nseg = (int) ((n_kv + SEG - 1) / SEG);
    while ((int) s.at_mask.size() < nseg) {
        g4_buf * a = g4_alloc_uncached(s.dev, (size_t) 4 * SEG * 4), * b = g4_alloc(s.dev, 8 * 4 * 64 * 4), * c = g4_alloc(s.dev, 8 * 4 * 2 * 4);
        GGML_ASSERT(a && b && c); s.at_mask.push_back(a); s.at_o.push_back(b); s.at_ml.push_back(c); s.at_mshadow.emplace_back(SEG, NAN); s.at_mB.push_back(0);
    }
    std::vector<int64_t> seqs; const size_t hb = (size_t) SEG * 128;
    for (int sg = 0; sg < nseg; ++sg) {
        const int cnt = (int) std::min<int64_t>(SEG, n_kv - (int64_t) sg * SEG);
        state::attn_prog * ap = nullptr; for (auto & a : s.aps) if (a.B >= cnt) { ap = &a; break; }
        if (!ap->m) { ensure_slots(1); ap->m = g4_load(s.dev, ap->img.data(), ap->img.size()); if (!ap->m) GGML_ABORT("g4npu: loading %s failed: %s", ap->name.c_str(), g4_last_error(s.dev)); s.n_resident++; }
        const int B = ap->B; float * mk = (float *) s.at_mask[sg]->host; float * sh = s.at_mshadow[sg].data();
        if (s.at_mB[sg] != B) { std::fill(s.at_mshadow[sg].begin(), s.at_mshadow[sg].end(), NAN); s.at_mB[sg] = B; }   // layout [4][B] changed
        for (int c = 0; c < B; ++c) {                                             // decode: usually one changed cell per token
            float mv = -30000.0f;
            if (c < cnt) { mv = mrow ? GGML_FP16_TO_FP32(mrow[(int64_t) sg * SEG + c]) : 0.0f; if (std::isinf(mv) || mv < -30000.0f) mv = -30000.0f; }
            if (sh[c] != mv) { sh[c] = mv; for (int r = 0; r < 4; ++r) mk[r * B + c] = mv; }
        }
        g4_buf vw[16]; g4_buf * in[18]; in[0] = s.at_q;
        for (int h = 0; h < 8; ++h) { vw[h] = view_of(m.seg[sg], h * hb, (size_t) B * 128); vw[8 + h] = view_of(m.seg[sg], (8 + h) * hb, (size_t) B * 128); }
        for (int j = 0; j < 16; ++j) in[1 + j] = &vw[j];
        g4_buf mb = view_of(s.at_mask[sg], 0, (size_t) 4 * B * 4); in[17] = &mb;
        g4_buf * out[2] = { s.at_o[sg], s.at_ml[sg] };
        const int64_t qs = g4_submit_run(s.dev, ap->m, in, out); if (qs < 0) GGML_ABORT("g4npu: attention submit failed: %s", g4_last_error(s.dev));
        seqs.push_back(qs); s.n_calls++;
    }
    for (int64_t qs : seqs) if (g4_wait(s.dev, qs)) GGML_ABORT("g4npu: attention run failed: %s", g4_last_error(s.dev));
    for (int sg = 0; sg < nseg; ++sg) { g4_invalidate(s.at_o[sg]); g4_invalidate(s.at_ml[sg]); }
    for (int hq = 0; hq < 32; ++hq) {                                             // log-sum-exp merge of the segment partials
        float M = -INFINITY; for (int sg = 0; sg < nseg; ++sg) M = std::max(M, ((const float *) s.at_ml[sg]->host)[hq * 2]);
        float acc[64] = {0}, den = 0;
        for (int sg = 0; sg < nseg; ++sg) {
            const float * ml = (const float *) s.at_ml[sg]->host + hq * 2; const float w = std::exp(ml[0] - M); den += w * ml[1];
            const float * o = (const float *) s.at_o[sg]->host + hq * 64; for (int d = 0; d < 64; ++d) acc[d] += w * o[d];
        }
        const float inv = den > 0 ? 1.0f / den : 0.0f;
        for (int d = 0; d < 64; ++d) *(float *) ((char *) node->data + d * node->nb[0] + hq * node->nb[1]) = acc[d] * inv;
    }
    s.n_attn++; s.t_attn += now_ms() - t0;
    return true;
}

// FLASH_ATTN_EXT for a prompt batch (T > 1 tokens) from the mirror: 16-token chunk programs, rows = token-major (t*4 + g),
// per chunk all segments queued, log-sum-exp merge per (token, q head). The causal mask comes from llama's mask rows.
bool attn_npu_batch(ggml_tensor * node) {
    state & s = S(); const ggml_tensor * q = node->src[0], * k = node->src[1], * v = node->src[2], * mask = node->src[3];
    if (s.aps16.empty()) return false;
    float prm[3]; memcpy(prm, node->op_params, sizeof prm);
    if (node->src[4] || prm[1] != 0.0f || prm[2] != 0.0f || q->type != GGML_TYPE_F32 || node->type != GGML_TYPE_F32) return false;
    const int T = (int) q->ne[1];
    if (q->ne[0] != 64 || q->ne[2] != 32 || q->ne[3] != 1 || k->ne[0] != 64 || k->ne[2] != 8 || v->ne[0] != 64) return false;
    if (is_turbo(k->type) || is_turbo(v->type) || !mask || mask->type != GGML_TYPE_F16 || mask->ne[1] < T) return false;
    const int il = kv_layer(k, 'k'); if (il < 0 || kv_layer(v, 'v') != il) return false;
    auto it = s.kvm.find(il); if (it == s.kvm.end() || it->second.bad) return false; auto & m = it->second;
    const int64_t n_kv = k->ne[1]; const int SEG = s.attn_seg; const size_t hb = (size_t) SEG * 128;
    if (mask->ne[0] < n_kv) return false;
    auto mrow = [&](int t) { return (const ggml_fp16_t *) ((const char *) mask->data + (size_t) t * mask->nb[1]); };
    {   const ggml_fp16_t * last = mrow(T - 1);                                          // the last token sees every visible cell
        for (int64_t c = 0; c < n_kv; ++c) { const float mv = GGML_FP16_TO_FP32(last[c]); if (std::isinf(mv) && mv < 0) continue;
            if (c >= (int64_t) m.written.size() || m.written[c] != 3) { s.n_attn_cpu++; return false; } } }
    const double t0 = now_ms(); const int TT = 16, R = 4 * TT;
    // KV walked in sub-blocks of SUB cells (largest attn16 bucket; views into the SEG-cell mirror segments): one 16-query
    // program over 16384 positions ran 2.6x slower than four over 4096 (19.8 vs 7.7 ms, 2026-11-20)
    const int SUB = s.aps16.back().B; const int nseg = (int) ((n_kv + SUB - 1) / SUB);
    if (!s.b_q) { s.b_q = g4_alloc_uncached(s.dev, (size_t) 8 * R * 64 * 4); GGML_ASSERT(s.b_q); }
    while ((int) s.b_mask.size() < nseg) {
        g4_buf * a = g4_alloc_uncached(s.dev, (size_t) R * SUB * 4), * b = g4_alloc(s.dev, (size_t) 8 * R * 64 * 4), * c = g4_alloc(s.dev, (size_t) 8 * R * 2 * 4);
        GGML_ASSERT(a && b && c); s.b_mask.push_back(a); s.b_o.push_back(b); s.b_ml.push_back(c);
    }
    std::vector<int64_t> seqs; std::vector<float> acc(64);
    for (int t0c = 0; t0c < T; t0c += TT) {
        const int nt = std::min(TT, T - t0c);
        float * qh = (float *) s.b_q->host;                                              // [8][R][64], row = t*4 + g
        for (int h = 0; h < 8; ++h) for (int t = 0; t < TT; ++t) for (int g = 0; g < 4; ++g) {
            float * dq = qh + ((size_t) h * R + t * 4 + g) * 64;
            if (t >= nt) { memset(dq, 0, 64 * 4); continue; }
            const int hq = h * 4 + g; const char * src = (const char *) q->data + (size_t) (t0c + t) * q->nb[1] + (size_t) hq * q->nb[2];
            for (int d = 0; d < 64; ++d) dq[d] = prm[0] * *(const float *) (src + d * q->nb[0]);
        }
        seqs.clear();
        for (int sg = 0; sg < nseg; ++sg) {
            const int cnt = (int) std::min<int64_t>(SUB, n_kv - (int64_t) sg * SUB);
            const int64_t c0 = (int64_t) sg * SUB; const int ms = (int) (c0 / SEG); const size_t off = (size_t) (c0 % SEG) * 128;   // mirror segment, row offset
            state::attn_prog * ap = nullptr; for (auto & a : s.aps16) if (a.B >= cnt) { ap = &a; break; }
            if (!ap->m) { ensure_slots(1); ap->m = g4_load(s.dev, ap->img.data(), ap->img.size()); if (!ap->m) GGML_ABORT("g4npu: loading %s failed: %s", ap->name.c_str(), g4_last_error(s.dev)); s.n_resident++; }
            const int B = ap->B; float * mk = (float *) s.b_mask[sg]->host;
            for (int t = 0; t < TT; ++t) {
                const ggml_fp16_t * mr = t < nt ? mrow(t0c + t) : nullptr; float * row0 = mk + (size_t) t * 4 * B;
                for (int c = 0; c < B; ++c) {
                    float mv = -30000.0f;
                    if (mr && c < cnt) { mv = GGML_FP16_TO_FP32(mr[c0 + c]); if (std::isinf(mv) || mv < -30000.0f) mv = -30000.0f; }
                    row0[c] = mv;
                }
                for (int g = 1; g < 4; ++g) memcpy(row0 + (size_t) g * B, row0, (size_t) B * 4);
            }
            g4_buf vw[16]; g4_buf * in[18]; in[0] = s.b_q;
            for (int h = 0; h < 8; ++h) { vw[h] = view_of(m.seg[ms], h * hb + off, (size_t) B * 128); vw[8 + h] = view_of(m.seg[ms], (8 + h) * hb + off, (size_t) B * 128); }
            for (int j = 0; j < 16; ++j) in[1 + j] = &vw[j];
            g4_buf mb = view_of(s.b_mask[sg], 0, (size_t) R * B * 4); in[17] = &mb;
            g4_buf * out[2] = { s.b_o[sg], s.b_ml[sg] };
            const int64_t qs = g4_submit_run(s.dev, ap->m, in, out); if (qs < 0) GGML_ABORT("g4npu: attention submit failed: %s", g4_last_error(s.dev));
            seqs.push_back(qs); s.n_calls++;
        }
        for (int64_t qs : seqs) if (g4_wait(s.dev, qs)) GGML_ABORT("g4npu: attention run failed: %s", g4_last_error(s.dev));
        for (int sg = 0; sg < nseg; ++sg) { g4_invalidate(s.b_o[sg]); g4_invalidate(s.b_ml[sg]); }
        for (int t = 0; t < nt; ++t) for (int h = 0; h < 8; ++h) for (int g = 0; g < 4; ++g) {
            const size_t row = (size_t) h * R + t * 4 + g; float M = -INFINITY;
            for (int sg = 0; sg < nseg; ++sg) M = std::max(M, ((const float *) s.b_ml[sg]->host)[row * 2]);
            std::fill(acc.begin(), acc.end(), 0.0f); float den = 0;
            for (int sg = 0; sg < nseg; ++sg) {
                const float * ml = (const float *) s.b_ml[sg]->host + row * 2; const float w = std::exp(ml[0] - M); den += w * ml[1];
                const float * o = (const float *) s.b_o[sg]->host + row * 64; for (int d = 0; d < 64; ++d) acc[d] += w * o[d];
            }
            const float inv = den > 0 ? 1.0f / den : 0.0f; const int hq = h * 4 + g;
            for (int d = 0; d < 64; ++d) *(float *) ((char *) node->data + d * node->nb[0] + hq * node->nb[1] + (size_t) (t0c + t) * node->nb[2]) = acc[d] * inv;
        }
    }
    s.n_attn16++; s.t_attn16 += now_ms() - t0;
    return true;
}

// ---------------------------------------------------------------- backend interface
const char * be_get_name(ggml_backend_t) { return "G4NPU"; }
void be_free(ggml_backend_t backend) {
    state & s = S();
    if (s.n_tok) GGML_LOG_INFO("g4npu per token (%ld tokens%s): backend %.1f ms = NPU %.1f + view swaps %.1f + absorbed CPU ops %.1f + rotations %.1f + other host %.1f; %.1f NPU calls\n",
        s.n_tok, s.stats_from ? ", after the warm-up window" : "", s.t_be / s.n_tok, s.t_npu / s.n_tok, s.t_view / s.n_tok, s.t_cpu / s.n_tok, s.t_hr / s.n_tok,
        (s.t_be - s.t_npu - s.t_view - s.t_cpu - s.t_hr) / s.n_tok, (double) s.n_calls / s.n_tok);
    if (s.f_n) GGML_LOG_INFO("g4npu: NPU at %.0f MHz on average\n", s.f_sum / s.f_n);
    if (s.n_attn || s.n_attn_cpu) GGML_LOG_INFO("g4npu attention: %ld layer-calls on the NPU (%.2f ms each incl. host), %ld fell back to the CPU; %zu mirrored layers\n",
        s.n_attn, s.n_attn ? s.t_attn / s.n_attn : 0.0, s.n_attn_cpu, s.kvm.size());
    if (s.n_resync) GGML_LOG_INFO("g4npu KV mirror: %ld cells re-copied after state restores (%.1f ms)\n", s.n_resync, s.t_resync);
    if (s.n_attn16) GGML_LOG_INFO("g4npu prompt attention: %ld layer-batches on the NPU, %.1f ms total\n", s.n_attn16, s.t_attn16);
    if (s.n_chk) GGML_LOG_INFO("g4npu attention check vs CPU (llama cache): %ld calls, per-head cos min %.6f mean %.6f, max rel err %.3g\n",
        s.n_chk, s.chk_min_cos, s.chk_sum_cos / (32.0 * s.n_chk), s.chk_max_rel);
    if (s.n_tok) GGML_LOG_INFO("g4npu per token: outside the backend %.1f ms (between its splits incl. the token loop), lock wait %.2f ms, %.1f backend splits, %.1f queued groups\n",
        s.t_gap / s.n_tok, s.t_lock / s.n_tok, (double) (s.n_graphs - s.stats_from) / s.n_tok, (double) s.n_groups / s.n_tok);
    if (s.pf_be > 0) GGML_LOG_INFO("g4npu prompt graphs (all): backend %.0f ms = NPU+views %.0f + absorbed CPU ops %.0f + other %.0f (CPU-backend matmuls run outside)\n",
        s.pf_be, s.pf_npu, s.pf_cpu, s.pf_be - s.pf_npu - s.pf_cpu);
    if (s.n_calls) GGML_LOG_INFO("g4npu: %ld weights packed (+%d expert layers), %.0f ms; %ld NPU calls, %.1f ms total (%.3f ms/call); expert views: %ld hits / %ld loads (%.1f ms); backend wall %.1f ms over %ld graph splits\n",
                                 s.n_packed, s.n_moe, s.t_pack, s.n_calls, s.t_npu, s.t_npu / s.n_calls, s.v_hit, s.v_miss, s.t_view, s.t_be, s.n_graphs);
    delete backend;
}
ggml_status be_graph_compute(ggml_backend_t, ggml_cgraph * cgraph) {
    state & s = S(); const double tlk = now_ms(); if (s.t_end > 0) s.t_gap += tlk - s.t_end;
    std::lock_guard<std::mutex> lk(s.mu); kv_resync(); const double tbe0 = now_ms(); s.t_lock += tbe0 - tlk;
    // tokens in this graph: activation rows of a MUL_MAT / expert ids (decode = 1)
    int n_tok = 1;
    for (int k = 0; k < cgraph->n_nodes; ++k) { const ggml_tensor * nd = cgraph->nodes[k];
        if (nd->op == GGML_OP_MUL_MAT && nd->src[1]) { n_tok = (int) ggml_nrows(nd->src[1]); break; }
        if (nd->op == GGML_OP_MUL_MAT_ID && nd->src[2]) { n_tok = (int) nd->src[2]->ne[1]; break; }
        if (nd->op == GGML_OP_RMS_NORM) { n_tok = (int) ggml_nrows(nd); break; } }
    // The NPU driver thread sleeps in poll() between calls; left alone the scheduler wakes it on a slow core (5x the CPU time
    // per token). Pin it to the fastest core while it is in here (single-token graphs); the old mask is restored on the way out
    // so threads it starts elsewhere (CPU prompt matmuls) do not inherit the pin.
    thread_local bool clamped = false;
    if (!clamped) { clamped = true; if (s.uclamp > 0) { const bool ok = set_uclamp_min(s.uclamp); G4LOG("uclamp.min %d on the NPU driver thread: %s\n", s.uclamp, ok ? "set" : strerror(errno)); } }
    bool pin_on = false; const double pf_npu0 = s.t_npu + s.t_view, pf_cpu0 = s.t_cpu;
    if (s.pin_cpu >= 0) {
        if (!s.have_mask) { s.have_mask = sched_getaffinity(0, sizeof s.orig_mask, &s.orig_mask) == 0; }
        cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(s.pin_cpu, &cs); pin_on = s.have_mask && sched_setaffinity(0, sizeof cs, &cs) == 0;
    } mif_set(true); s.last_use = now_ms(); s.n_graphs++;
    if (s.stats_from && s.n_graphs == s.stats_from) { s.t_npu = s.t_be = s.t_view = s.t_cpu = s.t_hr = s.t_gap = s.t_lock = 0; s.n_calls = s.n_tok = s.v_hit = s.v_miss = 0; }
    int c0 = -1;                                                       // pending run of absorbed (CPU) nodes [c0, i)
    auto flush_cpu = [&](int i1) { if (c0 >= 0) { const double tc = now_ms(); ggml_cgraph gv = ggml_graph_view(cgraph, c0, i1);
        if (s.set_threads) {      // single-token graphs: one thread (on the pinned core); batches (prompt): G4NPU_CPU_THREADS_BATCH
            const int want = n_tok > 1 ? s.cpu_threads_batch : s.cpu_threads; if (want != s.cur_threads) { s.set_threads(s.cpu, want); s.cur_threads = want; }
        }
        const bool unpin = pin_on && s.cur_threads > 1;           // CPU worker threads must not inherit the pin
        if (unpin) sched_setaffinity(0, sizeof s.orig_mask, &s.orig_mask); ggml_backend_graph_compute(s.cpu, &gv); c0 = -1; s.t_cpu += now_ms() - tc;
        if (unpin) { cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(s.pin_cpu, &cs); sched_setaffinity(0, sizeof cs, &cs); } } };
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_tensor * node = cgraph->nodes[i];
        const bool npu = node->op == GGML_OP_MUL_MAT || (node->op == GGML_OP_MUL_MAT_ID && is_exps(node->src[0], "_exps")) ||
                         (node->op == GGML_OP_GLU && s.experts && supports_moe_node(node));
        if (!npu) {
            if (node->op == GGML_OP_NONE || node->op == GGML_OP_RESHAPE || node->op == GGML_OP_VIEW || node->op == GGML_OP_PERMUTE || node->op == GGML_OP_TRANSPOSE) continue;
            if (!s.absorb) GGML_ABORT("g4npu: unsupported op %s", ggml_op_desc(node));
            if (s.attn_on && node->op == GGML_OP_SET_ROWS && (node->flags & GGML_TENSOR_FLAG_COMPUTE) && (kv_layer(node, 'k') >= 0 || kv_layer(node, 'v') >= 0)) {
                flush_cpu(i); kv_mirror_rows(node); c0 = i; continue;        // mirror for the NPU; the CPU still writes llama's cache
            }
            if (s.attn_on && node->op == GGML_OP_FLASH_ATTN_EXT && (node->flags & GGML_TENSOR_FLAG_COMPUTE)) {
                flush_cpu(i);
                if (node->src[0]->ne[1] > 1 ? attn_npu_batch(node) : attn_npu(node)) {
                    if (s.attn_check) {                                      // CPU reference from llama's own cache, per q head
                        const size_t nb = ggml_nbytes(node); std::vector<char> npu((const char *) node->data, (const char *) node->data + nb);
                        ggml_cgraph gv = ggml_graph_view(cgraph, i, i + 1); ggml_backend_graph_compute(s.cpu, &gv);
                        const float * a = (const float *) npu.data(), * b = (const float *) node->data; double mn = 2;
                        for (int hq = 0; hq < 32; ++hq) { double ab = 0, aa = 0, bb = 0, mx = 0, md = 0;
                            for (int d = 0; d < 64; ++d) { const double x = a[hq * 64 + d], y = b[hq * 64 + d]; ab += x * y; aa += x * x; bb += y * y; md = std::max(md, std::fabs(x - y)); mx = std::max(mx, std::fabs(y)); }
                            const double c = ab / std::sqrt(aa * bb + 1e-30); mn = std::min(mn, c); s.chk_sum_cos += c; s.chk_max_rel = std::max(s.chk_max_rel, md / (mx + 1e-30)); }
                        s.chk_min_cos = std::min(s.chk_min_cos, mn); s.n_chk++;
                        if (s.attn_check == 1) memcpy(node->data, npu.data(), nb);       // 1: keep the NPU result, 2: continue on the CPU result
                    }
                    continue;
                }
                const char * why = attn_why(node);                       // planned for the NPU, so what is left is the copy of K and V
                no_npu("attention (%s): %s", node->name, why ? why : "some of the words it looks at are not in the NPU's copy of the chat memory");
            }
            if (c0 < 0) c0 = i;
            continue;
        }
        flush_cpu(i);
        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) continue;
        switch (node->op) {
            case GGML_OP_MUL_MAT: {
                auto it = s.ready.find(node);
                if (it != s.ready.end()) { collect_packed(node, it->second); s.ready.erase(it); }
                else if ((s.async_mask & 1) || find_tpl((int) node->src[0]->ne[1], (int) node->src[0]->ne[0])->M > 1) run_mm_group(cgraph, i);
                else run_mul_mat(node);
                break;
            }
            case GGML_OP_MUL_MAT_ID: if (is_exps(node->src[0], "ffn_down")) run_moe(node); break;   // gate/up: fused into down
            default: break;                                                                       // GLU: fused
        }
    }
    flush_cpu(cgraph->n_nodes);
    GGML_ASSERT(s.ready.empty() && "g4npu: a queued MUL_MAT was never reached");
    if (pin_on) sched_setaffinity(0, sizeof s.orig_mask, &s.orig_mask);
    s.last_use = now_ms(); s.t_end = now_ms(); s.t_be += s.t_end - tbe0;
    if (n_tok > 1) { s.pf_be += s.t_end - tbe0; s.pf_npu += (s.t_npu + s.t_view) - pf_npu0; s.pf_cpu += s.t_cpu - pf_cpu0; }
    return GGML_STATUS_SUCCESS;
}
ggml_guid_t be_guid() { static ggml_guid guid = {0x67, 0x34, 0x6e, 0x70, 0x75, 0x2d, 0x74, 0x65, 0x6e, 0x73, 0x6f, 0x72, 0x2d, 0x67, 0x34, 0x01}; return &guid; }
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

const char * dev_get_name(ggml_backend_dev_t) { return "G4NPU"; }
const char * dev_get_description(ggml_backend_dev_t) { return "Google Tensor G4 NPU (libnpu_g4, raw)"; }
void dev_get_memory(ggml_backend_dev_t, size_t * free, size_t * total) { *free = 0; *total = 0; }
enum ggml_backend_dev_type dev_get_type(ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_ACCEL; }
void dev_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    props->name = dev_get_name(dev); props->description = dev_get_description(dev); props->type = dev_get_type(dev);
    dev_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = { /* async */ false, /* host_buffer */ false, /* buffer_from_host_ptr */ true, /* events */ false };
}
ggml_backend_t dev_init_backend(ggml_backend_dev_t dev, const char *) {
    if (!ready_all()) return nullptr;
    return new ggml_backend{ be_guid(), be_iface, dev, nullptr };
}
ggml_backend_buffer_type_t dev_get_buffer_type(ggml_backend_dev_t) { return ggml_backend_cpu_buffer_type(); }
ggml_backend_buffer_t dev_buffer_from_host_ptr(ggml_backend_dev_t, void * ptr, size_t size, size_t) { return ggml_backend_cpu_buffer_from_ptr(ptr, size); }
// a weight matrix or MoE expert the NPU does not take. Asked while llama.cpp plans a graph, so a stop comes at start, not in the middle of a chat
void layer_on_cpu(const ggml_tensor * op) {
    const ggml_tensor * w = op->src[0], * x = op->src[1]; if (!is_weight(w) || !ggml_backend_buffer_is_host(w->buffer)) return;   // (not a weight, or a GPU has it)
    const long long N = w->ne[1], K = w->ne[0]; const char * why;
    if (op->op == GGML_OP_MUL_MAT_ID) why = !S().experts ? "MoE experts need G4NPU_EXPERTS=rot and a model file made for it" : "no NPU program for experts of this size or type";
    else if (N < 256 || K < 512) return;                       // small: a step between programs
    else if (w->ne[2] != 1 || w->ne[3] != 1 || !ggml_is_contiguous(w)) why = "not a plain matrix";
    else if (x->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 || !ggml_is_contiguous(x)) why = "its input or output is not plain f32";
    else if (w->type != GGML_TYPE_F32 && !ggml_get_type_traits(w->type)->to_float) why = "weight type not known";
    else if (!find_tpl((int) N, (int) K)) why = "no NPU program for this size";
    else why = "more rows than G4NPU_MAX_M";
    no_npu("%s, %lld x %lld %s: %s", w->name, N, K, ggml_type_name(w->type), why);
}
bool dev_supports_op(ggml_backend_dev_t, const ggml_tensor * op) {
    if (!ready_all()) return false;
    switch (op->op) {
        case GGML_OP_NONE: case GGML_OP_RESHAPE: case GGML_OP_VIEW: case GGML_OP_PERMUTE: case GGML_OP_TRANSPOSE: return true;
        case GGML_OP_MUL_MAT: { const bool ok = supports_mul_mat(op); if (!ok) layer_on_cpu(op); return ok; }
        case GGML_OP_MUL_MAT_ID: { const bool ok = supports_moe_node(op); if (!ok) layer_on_cpu(op); return ok; }
        case GGML_OP_GLU: if (supports_moe_node(op)) return true; [[fallthrough]];
        default: {
            if (op->op == GGML_OP_FLASH_ATTN_EXT) { if (const char * why = attn_why(op)) no_npu("attention (%s): %s", op->name, why); }
            if (op->op == GGML_OP_SOFT_MAX && op->src[1]) no_npu("attention (%s) without flash attention: start llama.cpp with -fa on", op->name);
            if (!S().absorb || !S().cpu) return false;
            ggml_backend_dev_t cdev = ggml_backend_get_device(S().cpu); return cdev && ggml_backend_dev_supports_op(cdev, op);
        }
    }
}
bool dev_supports_buft(ggml_backend_dev_t, ggml_backend_buffer_type_t buft) { return ggml_backend_buft_is_host(buft); }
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
    /* .offload_op           = */ nullptr,
    /* .event_new            = */ nullptr,
    /* .event_free           = */ nullptr,
    /* .event_synchronize    = */ nullptr,
};
const char * reg_get_name(ggml_backend_reg_t) { return "G4NPU"; }
size_t reg_get_device_count(ggml_backend_reg_t) {              // llama.cpp gives up when a device it was shown does not start, so with G4NPU_ALLOW_CPU=1 look first
    return getenv("G4NPU_DISABLE") || (allow_cpu() && !ready()) ? 0 : 1;
}
ggml_backend_dev_t reg_get_device(ggml_backend_reg_t reg, size_t index) {
    GGML_ASSERT(index == 0); static ggml_backend_device dev = { dev_iface, reg, nullptr }; return &dev;
}
void * reg_get_proc_address(ggml_backend_reg_t, const char * name) {
    if (name && !strcmp(name, "ggml_backend_g4npu_kv_restored")) return (void *) ggml_backend_g4npu_kv_restored;
    return nullptr;
}
const ggml_backend_reg_i reg_iface = { reg_get_name, reg_get_device_count, reg_get_device, reg_get_proc_address };

} // namespace

ggml_backend_reg_t ggml_backend_g4npu_reg(void) {
    static ggml_backend_reg reg = { GGML_BACKEND_API_VERSION, reg_iface, nullptr };
    return &reg;
}
void ggml_backend_g4npu_stats(double * pack_ms, long * calls) { if (pack_ms) *pack_ms = S().t_pack; if (calls) *calls = S().n_calls; }

GGML_BACKEND_DL_IMPL(ggml_backend_g4npu_reg)
