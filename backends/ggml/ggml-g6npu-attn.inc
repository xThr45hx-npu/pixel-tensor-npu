// ggml-g6npu-attn.inc — FLASH_ATTN_EXT on the NPU (included into ggml-g6npu.cpp's anonymous namespace). G6NPU_ATTN=1 enables.
//
// GQA attention over a copy of llama.cpp's KV cache kept in NPU buffers, the "mirror". The programs have 8 kv lanes with 4 q rows
// per lane per token, one program set per head dim (64: LFM2.5, Llama-3.2-1B; 128: Llama-3.x 3B/8B, Qwen, Mistral). A model maps
// onto the lanes: kv heads h < n_kv (n_kv divides 8) each own 8 / n_kv lanes and their q heads fill those lanes 4 at a time; a kv
// head's mirror buffers are passed to each of its lanes (no copies); unused q rows are zero. So 8 kv / 32 q, 8 / 24, 4 / 28 and
// 2 / 16 all run on the same programs. Mirror: per attention layer, segments of G6NPU_ATTN_SEG cells (default 4096); per kv head,
// K as int8 codes [cell][hd] and V as uint4 codes (code + 8, nibbles low first), each with an f32 scale per cell (per-row symmetric; uint4
// with an MSE-searched clip). Measured against exact attention over the same cache rows (5k prompt): worst row 0.991
// (prefill) / 0.994 (decode), mean 0.9986. int4 K was much worse (worst row 0.66): scores feed the softmax. The format is
// read from the programs' input sizes (uint4 K programs also work).
// Basis: with a turbo KV cache, llama.cpp zero-pads each 64-dim head to 128 and works in TurboQuant's rotated basis
// R = diag(s2) H diag(s1) / sqrt(128) (ggml-cpu ops.cpp ggml_compute_forward_turbo_wht, same signs as ggml-turbo-quant.c):
// q arrives as R [q; 0], turbo3 rows decode to ~R [k; 0], and the output is expected as R [o; 0]. The mirror undoes R, keeps
// the 64 real dims (q has nothing outside them, so q.k is unchanged and turbo3's noise outside them is dropped), and applies
// its own 64-point random-sign Hadamard so the codes cope with outlier channels; the output goes back the same way. With the
// Hadamard signs = TurboQuant's s1[0..63] and H128 = [[H64, H64], [H64, -H64]] the two transforms cancel: a 128-wide turbo row
// x maps to y = (s2_lo x_lo + s2_hi x_hi) / sqrt(2), and the output o back to [s2_lo o, s2_hi o] / sqrt(2) (no WHT at all). With an
// f16/f32 cache (head 64, no rotation) only the Hadamard is used. First call checks that q really is zero outside 64 dims.
// With a turbo cache and real 128-dim heads (q has energy outside 64 dims on the first call), the full R^T and a 128-point
// Hadamard are used instead (needs the head-dim-128 programs).
// Programs (kernels manifest lines `attn <dir>`, one per head dim; the head dim is read from the programs' q input size):
// <dir>/C1_B<b> (one token) and <dir>/C64_B<b> (64 tokens), b = 1024..16384 (a missing bucket uses the next larger one),
// compiled from TFLite graphs with the beta Tensor SDK (published with the LFM model on Hugging Face): per segment an
// unnormalized output + row max + row sum (exp offset against fp16 flush-to-zero), merged on the CPU (log-sum-exp).
// Full-softmax programs lose the tail to fp16 flush-to-zero past ~1k cells; the 64-token programs slow down sharply above
// 4096 cells (on-chip memory), hence 4096-cell segments.
// Optional lanes programs <dir>/L1_B<b> (one token, b below the segment size): 6 inputs (q, the four head-major segment arrays,
// mask) and batched ops instead of 34 inputs and per-head ops: the fixed cost per call drops (~0.62 -> 0.37 ms at 1024 cells).
// Mirror sync: every call compares each cell's K row prefix (kv head 0, 16 bytes) with a saved copy and re-quantizes the cells that changed,
// so new tokens, prompt-cache restores and anything else the server does to the cache need no hooks.
// Env: G6NPU_ATTN=1, G6NPU_ATTN_MIN (n_kv below which the CPU keeps the op, default 0 = never), G6NPU_ATTN_MAX (default 131072),
// G6NPU_ATTN_SEG (segment cells, one of 1024..16384, default 4096), G6NPU_ATTN_CHECK=n (compare the first n nodes with exact
// f32 attention over the cache rows, prints cosines), G6NPU_PROF=1 (time split at exit).
namespace att {
constexpr int PL = 8, PG = 4, NBK = 5, TB = 64, HDM = 128, NSET = 2;   // program kv lanes, q rows per lane per token; sets: hd 64, 128
const int BK[NBK] = { 1024, 2048, 4096, 8192, 16384 };
// TurboQuant WHT signs (copied from ggml-cpu/ops.cpp turbo_wht_s1/s2)
const float TW_S1[128] = {-1,1,1,-1,-1,1,-1,1,-1,-1,1,1,1,1,1,1,1,-1,1,-1,1,-1,-1,1,1,1,-1,1,1,-1,-1,-1,-1,1,1,-1,1,1,-1,1,-1,1,1,-1,-1,1,-1,1,1,1,1,-1,-1,-1,-1,-1,1,-1,1,1,1,1,-1,1,-1,-1,1,-1,-1,-1,1,-1,-1,-1,1,-1,-1,-1,1,1,1,-1,-1,1,1,1,-1,-1,1,1,-1,1,1,-1,1,-1,-1,1,1,-1,1,-1,1,-1,1,1,1,1,-1,1,-1,1,1,-1,1,1,-1,-1,-1,-1,-1,1,1,-1,1,1,-1,1};
const float TW_S2[128] = {1,1,1,1,-1,1,1,-1,1,-1,-1,-1,1,-1,-1,-1,1,1,-1,-1,1,-1,1,-1,1,-1,-1,1,-1,1,1,1,1,1,-1,-1,-1,1,-1,-1,-1,-1,-1,-1,1,1,1,-1,1,-1,1,1,1,-1,-1,1,-1,-1,-1,-1,-1,-1,1,1,1,-1,1,-1,-1,-1,-1,1,-1,1,-1,1,-1,-1,1,1,-1,1,-1,1,1,-1,1,-1,-1,-1,-1,1,-1,-1,1,-1,1,-1,1,1,1,-1,-1,1,-1,1,-1,1,1,-1,-1,1,-1,1,-1,1,1,-1,1,-1,1,-1,-1,-1,-1,-1,1,-1};
void fwht(float * x, int n) { for (int h = 1; h < n; h <<= 1) for (int i = 0; i < n; i += 2 * h) for (int j = i; j < i + h; ++j) { const float a = x[j], b = x[j + h]; x[j] = a + b; x[j + h] = a - b; } }
void tw_inv(float * x, int g) { for (int i = 0; i < g; ++i) x[i] *= TW_S2[i]; fwht(x, g); const float k = 1 / std::sqrt((float) g); for (int i = 0; i < g; ++i) x[i] *= k * TW_S1[i]; }   // R^T
void tw_fwd(float * x, int g) { for (int i = 0; i < g; ++i) x[i] *= TW_S1[i]; fwht(x, g); const float k = 1 / std::sqrt((float) g); for (int i = 0; i < g; ++i) x[i] *= k * TW_S2[i]; }   // R
float HS[HDM];                                               // mirror Hadamard signs (fixed; = TW_S1, see header)
float hk(int hd) { return hd == 64 ? 0.125f : 0.088388347648f; }   // 1 / sqrt(hd)
void h_fwd(float * x, int hd) { for (int i = 0; i < hd; ++i) x[i] *= HS[i]; fwht(x, hd); const float k = hk(hd); for (int i = 0; i < hd; ++i) x[i] *= k; }
void h_inv(float * x, int hd) { fwht(x, hd); const float k = hk(hd); for (int i = 0; i < hd; ++i) x[i] *= k * HS[i]; }
bool is_turbo(ggml_type t) { const char * n = ggml_type_name(t); return n && strncmp(n, "turbo", 5) == 0; }
void tw128_in(const float * x, float * y) {                  // == h_fwd(first 64 of tw_inv(x, 128), 64) with HS = TW_S1[0..63]
    const float32x4_t r = vdupq_n_f32(0.70710678f);
    for (int i = 0; i < 64; i += 4) vst1q_f32(y + i, vmulq_f32(vfmaq_f32(vmulq_f32(vld1q_f32(TW_S2 + i), vld1q_f32(x + i)),
                                                                vld1q_f32(TW_S2 + 64 + i), vld1q_f32(x + 64 + i)), r));
}
void tw128_out(const float * y, float * o) {                 // == tw_fwd([h_inv(y, 64); 0], 128)
    const float32x4_t r = vdupq_n_f32(0.70710678f);
    for (int i = 0; i < 64; i += 4) { const float32x4_t v = vmulq_f32(vld1q_f32(y + i), r);
        vst1q_f32(o + i, vmulq_f32(vld1q_f32(TW_S2 + i), v)); vst1q_f32(o + 64 + i, vmulq_f32(vld1q_f32(TW_S2 + 64 + i), v)); }
}
struct seg { g6_buf * hm[4] = {}; g6_buf * a[4][PL] = {}; g6_buf * v[NBK][4][PL] = {}; };   // hm = kc, ks, vc, vs of all kv heads, head-major
                                                             // (head stride = the segment's array size); a = per-head windows of hm (full segment),
                                                             // v = per-head prefix windows per bucket (made on first use: only the last, partly filled
                                                             // segment needs them). Per-head programs take a / v, lanes programs take hm whole.
struct layer { int set = 0, hd = 64, kvh = 8; std::vector<seg *> segs; std::vector<uint8_t> fp;
                int64_t wm = 0; bool wrote = false, ovf = false; std::vector<int64_t> pend; };   // sync fast path: cells synced up to wm; cells written by
                                                                                     // claimed SET_ROWS since the last sync (wrote = any)
int SEG = 4096, BSEG = 2;   // segment cells (G6NPU_ATTN_SEG = any bucket; 4096 avoids the T=64 cliff), its bucket
struct pset {                                                // one program set (head dim hd)
    bool on = false; int hd = 0, kb = 0; std::string dir;   // kb: K bytes per row (hd / 2 uint4, hd int8)
    void * g[2][NBK] = {};                                   // [one token, 64 tokens][bucket]
    void * l[NBK] = {};                                      // lanes programs (one token, bucket < segment): 6 inputs, whole head-major segments
    g6_buf * q[2] = {}, * o[2] = {}, * ml[2] = {};
};
struct st {
    bool on = false, tried = false; int turbo64 = -1; int64_t min_kv = 0, max_kv = 131072;   // turbo64: 128-wide turbo rows hold a 64-dim head
    pset ps[NSET];
    g6_buf * mask[2][NBK] = {}, * zero[2][NBK] = {};        // [R, B] masks (R = T * PG rows), shared by the sets
    std::vector<int32_t> mrow[2][NBK];                       // per mask row: visible prefix currently written (-1 = irregular)
    double t_mask = 0; long n_skip = 0;
    std::unordered_map<const void *, layer> layers;          // key: the K cache view's data pointer
    std::vector<float> M, L, O, row;
    double t_sync = 0, t_npu = 0, t_all = 0; long n_nodes = 0, n_calls = 0, n_cells = 0, n_fast = 0, n_full = 0, n_sentinel = 0, n_lanes = 0;
    struct bprof { long n = 0, nv = 0; double wall = 0, sub = 0, dev = 0, fw = 0, tpu = 0; } bp[NSET][2][NBK];   // G6NPU_PROF: per set/tokens/bucket
};
st & A() { static st & a = *new st; return a; }             // never destroyed, like S()

void dcclean(const void * p, size_t n) {                     // clean CPU cache lines [p, p+n) to the point of coherency
    uintptr_t a = (uintptr_t) p & ~(uintptr_t) 63, e = (uintptr_t) p + n;
    for (; a < e; a += 64) __asm__ volatile("dc cvac, %0" :: "r"(a) : "memory");
}
void dsb() { __asm__ volatile("dsb sy" ::: "memory"); }     // once before each submit (covers mirror, q and mask writes)
size_t arr_bytes(int which, int b, const pset & p) {        // K codes / V uint4 / f32 scales
    return which == 0 ? (size_t) BK[b] * p.kb : which == 2 ? (size_t) BK[b] * p.hd / 2 : (size_t) BK[b] * 4;
}
bool load_set(const std::string & dir) {                     // probe one program dir; false = not usable
    st & a = A(); int hd = 0, kb = 0; void * g[2][NBK] = {};
    for (int tv = 0; tv < 2; ++tv) for (int b = 0; b < NBK; ++b) {
        char d[1024]; snprintf(d, sizeof d, "%s/C%d_B%d", dir.c_str(), tv ? TB : 1, BK[b]);
        if (access((std::string(d) + "/p1.bin").c_str(), R_OK)) {                // a missing bucket falls back to the next larger one
            if (b == BSEG) { GGML_LOG_WARN("g6npu: attention program %s missing — set %s skipped\n", d, dir.c_str()); return false; }
            continue;
        }
        g6_prog * p = g6_load(S().dev, d); if (!p) { GGML_LOG_WARN("g6npu: cannot load attention program %s\n", d); return false; }
        void * gg = g6_bind(S().dev, p, nullptr); if (!gg) return false;
        const int R = (tv ? TB : 1) * PG; const size_t q0 = g6_in_size(gg, 0);
        const int h = (int) (q0 / ((size_t) PL * R * 4));
        if (!hd) hd = h;
        const int k = g6_in_size(gg, 1) == (size_t) BK[b] * hd ? hd : hd / 2;     // int8 K programs (V stays uint4) or uint4 K
        if (!kb) kb = k;
        if (h != hd || k != kb || (hd != 64 && hd != 128) || q0 != (size_t) PL * R * hd * 4 || g6_in_size(gg, 1 + 2 * PL) != (size_t) BK[b] * hd / 2 ||
            g6_out_size(gg, 1) != (size_t) PL * R * 2 * 4) {
            GGML_LOG_WARN("g6npu: %s: unexpected I/O layout (want 8 lanes x 4 rows, uint4 V, partial outputs) — set skipped\n", d); return false;
        }
        g[tv][b] = gg;
    }
    pset & s = a.ps[hd == 64 ? 0 : 1]; if (s.on) { GGML_LOG_WARN("g6npu: two attention sets for head dim %d — %s skipped\n", hd, dir.c_str()); return false; }
    s.on = true; s.hd = hd; s.kb = kb; s.dir = dir; memcpy(s.g, g, sizeof g);
    for (int tv = 0; tv < 2; ++tv) {
        const int R = (tv ? TB : 1) * PG;
        s.q[tv] = g6_alloc(S().dev, (size_t) PL * R * hd * 4); s.o[tv] = g6_alloc(S().dev, (size_t) PL * R * hd * 4);
        s.ml[tv] = g6_alloc(S().dev, (size_t) PL * R * 2 * 4); GGML_ASSERT(s.q[tv] && s.o[tv] && s.ml[tv]);
    }
    // lanes programs L1_B<b> (optional, b < segment): q, kc/ks/vc/vs as whole head-major segments [8 heads, SEG cells, ...] (the
    // program slices the first b cells: free), mask. ~0.37 / 0.45 ms per call vs ~0.62 / 0.71 per-head at b = 1024 / 2048 (hd 128);
    // per-head stays faster at 4096 and for 64 tokens. Used for models with 8 kv heads (lane = head); built for one segment size.
    int nl = 0;
    for (int b = 0; b < BSEG && !getenv("G6NPU_ATTN_NOLANES"); ++b) {
        char d[1024]; snprintf(d, sizeof d, "%s/L1_B%d", dir.c_str(), BK[b]);
        if (access((std::string(d) + "/p1.bin").c_str(), R_OK)) continue;
        g6_prog * p = g6_load(S().dev, d); void * gg = p ? g6_bind(S().dev, p, nullptr) : nullptr; if (!gg) continue;
        const size_t Sg = (size_t) PL * SEG;
        if (g6_in_size(gg, 0) != (size_t) PL * PG * hd * 4 || g6_in_size(gg, 1) != Sg * kb || g6_in_size(gg, 2) != Sg * 4 || g6_in_size(gg, 3) != Sg * hd / 2 ||
            g6_in_size(gg, 4) != Sg * 4 || g6_in_size(gg, 5) != (size_t) PG * BK[b] * 4 || g6_out_size(gg, 1) != (size_t) PL * PG * 2 * 4) {
            GGML_LOG_WARN("g6npu: %s: not a lanes program for %d-cell segments — skipped\n", d, SEG); g6_unbind(S().dev, gg); continue;
        }
        s.l[b] = gg; ++nl;
    }
    GGML_LOG_INFO("g6npu: attention head dim %d on the NPU (%s K + int4 V mirror, %s%s)\n", hd, kb == hd ? "int8" : "int4", dir.c_str(),
                  nl ? ", lanes programs for short segments" : "");
    return true;
}
bool init() {                                                // programs + I/O buffers; once
    st & a = A(); if (a.tried) return a.on; a.tried = true;
    for (int i = 0; i < HDM; ++i) HS[i] = TW_S1[i];          // makes the turbo round trip collapse for 64-dim heads (see header)
    const char * e = getenv("G6NPU_ATTN");
    if (!e || !*e) { no_npu("attention: set G6NPU_ATTN=1 for the NPU, or G6NPU_ATTN=0 to keep only attention on the CPU"); return false; }
    if (atoi(e) <= 0) return false;                          // asked for the CPU
    if (attn_dirs().empty()) { no_npu("attention: %s/manifest.txt lists no attention programs", kernels_dir().c_str()); return false; }
    if (const char * m = getenv("G6NPU_ATTN_MIN")) a.min_kv = atoll(m);
    if (const char * m = getenv("G6NPU_ATTN_MAX")) a.max_kv = atoll(m);
    if (const char * m = getenv("G6NPU_ATTN_SEG")) for (int b = 0; b < NBK; ++b) if (BK[b] == atoi(m)) { SEG = BK[b]; BSEG = b; }
    for (const auto & d : attn_dirs()) a.on |= load_set(d);
    if (!a.on) { no_npu("attention: none of the attention programs in %s could be used, the lines above say why", kernels_dir().c_str()); return false; }
    GGML_LOG_INFO("g6npu: attention on the NPU for n_kv %lld..%lld, segments %d\n", (long long) a.min_kv, (long long) a.max_kv, SEG);
    if (getenv("G6NPU_PROF")) atexit([] { st & x = A();
        fprintf(stderr, "[g6npu] prof attention: %ld nodes, %ld calls (%ld skipped), %ld cells synced; total %.1f ms (sync %.1f, mask %.1f, npu %.1f)\n",
                x.n_nodes, x.n_calls, x.n_skip, x.n_cells, x.t_all, x.t_sync, x.t_mask, x.t_npu);
        fprintf(stderr, "[g6npu] prof attention sync: %ld fast, %ld full (%ld after a sentinel mismatch); %ld lanes-program calls\n", x.n_fast, x.n_full, x.n_sentinel, x.n_lanes);
        for (int si = 0; si < NSET; ++si) for (int t = 0; t < 2; ++t) for (int b = 0; b < NBK; ++b) { const auto & p = x.bp[si][t][b]; if (!p.n) continue;
            fprintf(stderr, "[g6npu] prof attention hd %d %s B%d: %ld calls, per call wall %.3f ms (submit %.3f), device %.3f, firmware %.3f, tpu work %.3f ms\n",
                    x.ps[si].hd, t ? "64-token" : "1-token", BK[b], p.n, p.wall / p.n, p.sub / p.n, p.nv ? p.dev / p.nv : -1.0, p.nv ? p.fw / p.nv : -1.0, p.nv ? p.tpu / p.nv : -1.0); } });
    return true;
}
g6_buf * mask_buf(int tv, int b, bool zero) {                // [R, B] f32; zero = every position visible (allocated once)
    st & a = A(); g6_buf *& m = zero ? a.zero[tv][b] : a.mask[tv][b];
    if (!m) { m = g6_alloc_wc(S().dev, (size_t) (tv ? TB : 1) * PG * BK[b] * 4); GGML_ASSERT(m); memset(m->host, 0, m->size); g6_flush(m);
              if (!zero) a.mrow[tv][b].assign((size_t) (tv ? TB : 1) * PG, BK[b]); }
    return m;
}
seg * seg_new(const layer & L) {
    const pset & p = A().ps[L.set]; seg * s = new seg();
    for (int w = 0; w < 4; ++w) {
        const size_t hs = arr_bytes(w, BSEG, p);             // head stride (page multiple: BK * 4 bytes at least)
        s->hm[w] = g6_alloc_wc(S().dev, hs * L.kvh); GGML_ASSERT(s->hm[w] && "g6npu: KV mirror allocation failed");   // host-write-only: uncached with Tachyon
        memset(s->hm[w]->host, 0, s->hm[w]->size); g6_flush(s->hm[w]);
        for (int h = 0; h < L.kvh; ++h) { s->a[w][h] = g6_view(S().dev, s->hm[w], h * hs, hs); GGML_ASSERT(s->a[w][h] && "g6npu: KV mirror view failed");
                                          s->v[BSEG][w][h] = s->a[w][h]; }
    }
    return s;
}
void seg_free(seg * s) {                                     // windows first (v[BSEG] are the ones in a), then the buffers under them
    for (int b = 0; b < NBK; ++b) for (int w = 0; w < 4; ++w) for (int h = 0; h < PL; ++h) if (b != BSEG && s->v[b][w][h]) g6_view_free(s->v[b][w][h]);
    for (int w = 0; w < 4; ++w) { for (int h = 0; h < PL; ++h) if (s->a[w][h]) g6_view_free(s->a[w][h]); if (s->hm[w]) g6_buf_free(s->hm[w]); }
    delete s;
}
int drop_range(const char * lo, const char * hi) {           // the KV cache in [lo, hi) goes: so do its mirrors. The next cache may get the same address
    st & a = A(); int n = 0;
    for (auto it = a.layers.begin(); it != a.layers.end();) {
        const char * k = (const char *) it->first; if (k < lo || k >= hi) { ++it; continue; }
        for (seg * s : it->second.segs) seg_free(s); it = a.layers.erase(it); ++n;
    }
    if (a.layers.empty()) a.turbo64 = -1;                    // a property of the model
    return n;
}
void quant_row(const float * x, int hd, uint8_t * codes, float * scale) {   // per-row symmetric int4, MSE-searched clip -> nibbles (code + 8)
    float32x4_t vx[HDM / 4]; float32x4_t am = vdupq_n_f32(0); const int nv = hd / 4;
    for (int i = 0; i < nv; ++i) { vx[i] = vld1q_f32(x + 4 * i); am = vmaxq_f32(am, vabsq_f32(vx[i])); }
    const float amax = vmaxvq_f32(am);
    static const float F[5] = { 1.0f, 0.9f, 0.8f, 0.7f, 0.6f }; float best = INFINITY, bs = 0;
    const float32x4_t lo = vdupq_n_f32(-8.0f), hi = vdupq_n_f32(7.0f);
    for (int f = 0; f < 5 && amax > 0; ++f) {
        const float sc = amax * F[f] / 7; const float32x4_t vs = vdupq_n_f32(sc), vi = vdupq_n_f32(1 / sc); float32x4_t e = vdupq_n_f32(0);
        for (int i = 0; i < nv; ++i) { const float32x4_t c = vminq_f32(hi, vmaxq_f32(lo, vrndnq_f32(vmulq_f32(vx[i], vi))));
                                       const float32x4_t d = vfmsq_f32(vx[i], c, vs); e = vfmaq_f32(e, d, d); }   // d = x - c s (sign irrelevant)
        const float ef = vaddvq_f32(e); if (ef < best) { best = ef; bs = sc; }
    }
    const float32x4_t vi = vdupq_n_f32(bs > 0 ? 1 / bs : 0), v8 = vdupq_n_f32(8.0f);
    alignas(16) int32_t c[HDM];
    for (int i = 0; i < nv; ++i) vst1q_s32(c + 4 * i, vcvtq_s32_f32(vaddq_f32(vminq_f32(hi, vmaxq_f32(lo, vrndnq_f32(vmulq_f32(vx[i], vi)))), v8)));
    for (int i = 0; i < hd; i += 2) codes[i / 2] = (uint8_t) (c[i] | c[i + 1] << 4);
    *scale = bs;
}
void quant_row8(const float * x, int hd, int8_t * c, float * s) {   // per-row symmetric int8 (K when the programs take int8 K)
    float32x4_t am = vdupq_n_f32(0); for (int i = 0; i < hd; i += 4) am = vmaxq_f32(am, vabsq_f32(vld1q_f32(x + i)));
    const float m = vmaxvq_f32(am); const float32x4_t vi = vdupq_n_f32(m > 0 ? 127 / m : 0);
    for (int i = 0; i < hd; i += 4) { alignas(16) int32_t t[4]; vst1q_s32(t, vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i), vi)));
        for (int j = 0; j < 4; ++j) c[i + j] = (int8_t) t[j]; }                 // |t| <= 127
    *s = m / 127;
}
void row_mirror(const ggml_tensor * t, const char * p, int hd, float * y) {   // one cache row (DP wide) -> hd dims in the mirror basis
    const int DP = (int) t->ne[0]; float x[HDM];
    if (t->type == GGML_TYPE_F32) memcpy(x, p, DP * 4);
    else if (t->type == GGML_TYPE_F16) for (int i = 0; i < DP; ++i) x[i] = GGML_FP16_TO_FP32(((const ggml_fp16_t *) p)[i]);
    else ggml_get_type_traits(t->type)->to_float(p, x, DP);
    if (is_turbo(t->type) && DP == 128 && hd == 64) { tw128_in(x, y); return; }
    if (is_turbo(t->type)) tw_inv(x, DP);
    memcpy(y, x, hd * 4); h_fwd(y, hd);
}
// Bring cells [0, n_kv) of the mirror up to date. A cell is re-quantized when the fingerprint of its K row (the first 16 bytes of the
// head-0 row: 8 f16 / 4 f32 values; K rows of different contexts never share them) differs from the saved one.
// Full scan: every cell (one strided 16-byte compare each, O(n_kv) per layer per token: 3.3 ms/token at ~1.6k on Llama-3.2-3B).
// Fast path (one-token graphs whose KV write went through set_rows() below): only the cells that write recorded, the last 256
// cells below the watermark and anything new above it, plus sentinels (every 64th cell). Anything written outside a graph (state
// restore) or in place on the CPU (K-shift) changes a run of cells: a sentinel or the tail window misses -> full scan.
// G6NPU_ATTN_SYNC=full disables the fast path.
void sync(layer & L, const ggml_tensor * k, const ggml_tensor * v, int64_t n_kv, int64_t n_tok) {
    st & a = A(); const pset & p = a.ps[L.set]; const size_t rs = std::min<size_t>(16, ggml_row_size(k->type, k->ne[0]));
    while ((int64_t) L.segs.size() * SEG < n_kv) L.segs.push_back(seg_new(L));
    if (L.fp.size() < (size_t) n_kv * rs) L.fp.resize((size_t) n_kv * rs, 0xA5);   // never matches a real row by accident (0xA5 run)
    const int hd = L.hd, kb = p.kb; float x[HDM];
    auto cell = [&](int64_t c) {
        const char * k0 = (const char *) k->data + c * k->nb[1];
        if (!memcmp(k0, L.fp.data() + c * rs, rs)) return;
        memcpy(L.fp.data() + c * rs, k0, rs); ++a.n_cells;
        seg * s = L.segs[c / SEG]; const int64_t r = c % SEG;
        for (int h = 0; h < L.kvh; ++h) {
            uint8_t * kc = (uint8_t *) s->a[0][h]->host + r * kb; float * ks = (float *) s->a[1][h]->host + r;
            uint8_t * vc = (uint8_t *) s->a[2][h]->host + r * hd / 2; float * vs = (float *) s->a[3][h]->host + r;
            row_mirror(k, k0 + h * k->nb[2], hd, x); if (kb == hd) quant_row8(x, hd, (int8_t *) kc, ks); else quant_row(x, hd, kc, ks);
            row_mirror(v, (const char *) v->data + c * v->nb[1] + h * v->nb[2], hd, x); quant_row(x, hd, vc, vs);
            dcclean(kc, kb); dcclean(ks, 4); dcclean(vc, hd / 2); dcclean(vs, 4);
        }
    };
    static const bool fast_off = getenv("G6NPU_ATTN_SYNC") && !strcmp(getenv("G6NPU_ATTN_SYNC"), "full");
    bool full = fast_off || n_tok != 1 || !L.wrote || L.ovf || L.wm <= 0;
    if (!full) {
        const int64_t tail0 = std::max<int64_t>(0, std::min(L.wm, n_kv) - 256);
        for (int64_t c = 0; c < tail0; c += 64)
            if (memcmp((const char *) k->data + c * k->nb[1], L.fp.data() + c * rs, rs)) { full = true; ++a.n_sentinel; break; }
        if (!full) {
            for (int64_t c : L.pend) if (c >= 0 && c < n_kv) cell(c);
            for (int64_t c = tail0; c < n_kv; ++c) cell(c);
            ++a.n_fast;
        }
    }
    if (full) { for (int64_t c = 0; c < n_kv; ++c) cell(c); ++a.n_full; }
    L.pend.clear(); L.wrote = false; L.ovf = false; L.wm = n_kv;
}
// KV-cache writes the scheduler offers here (claimed only for caches the mirror tracks, F16/F32, one stream): do the row write,
// then record the cells for sync()'s fast path. Other SET_ROWS stay on the CPU backend.
layer * setrows_layer(const ggml_tensor * op) {
    const ggml_tensor * base = op->view_src ? op->view_src : op;
    auto it = A().layers.find(base->data); return it == A().layers.end() ? nullptr : &it->second;
}
bool kcache_name(const ggml_tensor * t) { return !strncmp(t->name, "cache_", 6) && strstr(t->name, "k_l"); }   // llama.cpp "cache_%sk_l%d"
bool setrows_ok(const ggml_tensor * op) {
    if (!A().on || op->op != GGML_OP_SET_ROWS) return false;
    const ggml_tensor * src = op->src[0], * idx = op->src[1], * base = op->view_src ? op->view_src : op;
    if (!src || !idx || src->type != GGML_TYPE_F32 || (idx->type != GGML_TYPE_I64 && idx->type != GGML_TYPE_I32)) return false;
    if ((op->type != GGML_TYPE_F16 && op->type != GGML_TYPE_F32) || op->nb[0] != ggml_type_size(op->type) || base->ne[2] != 1 || base->ne[3] != 1) return false;
    if (src->ne[2] != 1 || src->ne[3] != 1 || src->ne[0] != op->ne[0] || idx->ne[0] != src->ne[1] || !ggml_is_contiguous(idx) || src->nb[0] != 4) return false;
    return setrows_layer(op) != nullptr || kcache_name(base);   // by name too: a graph planned before the first attention call
}
void set_rows(ggml_tensor * op) {
    const ggml_tensor * src = op->src[0], * idx = op->src[1]; const int64_t n = src->ne[0], rows = src->ne[1];
    const ggml_tensor * base = op->view_src ? op->view_src : op;
    watch(base); layer * L = &A().layers[base->data];          // created here if attention has not run yet (run() fills it in)
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t c = idx->type == GGML_TYPE_I64 ? ((const int64_t *) idx->data)[r] : ((const int32_t *) idx->data)[r];
        GGML_ASSERT(c >= 0 && c < op->ne[1]);
        const float * x = (const float *) ((const char *) src->data + r * src->nb[1]); char * d = (char *) op->data + c * op->nb[1];
        if (op->type == GGML_TYPE_F16) ggml_fp32_to_fp16_row(x, (ggml_fp16_t *) d, n); else memcpy(d, x, (size_t) n * 4);
        if (L->pend.size() < 65536) L->pend.push_back(c); else L->ovf = true;   // attention not on the NPU for a while: full scan next
    }
    L->wrote = true;
}
// head dim in the mirror for this node (-1: no program set); turbo 128-wide rows hold a 64-dim head unless q says otherwise
int node_hd(const ggml_tensor * k) {
    const st & a = A(); const int DP = (int) k->ne[0];
    if (is_turbo(k->type) && DP == 128) {
        if (a.turbo64 == 1) return a.ps[0].on ? 64 : -1;
        if (a.turbo64 == 0) return a.ps[1].on ? 128 : -1;
        return a.ps[0].on ? 64 : a.ps[1].on ? 128 : -1;     // not known before the first run (run() checks q, then decides)
    }
    if (DP == 64) return a.ps[0].on ? 64 : -1;
    if (DP == 128) return a.ps[1].on ? 128 : -1;
    return -1;
}
bool supports(const ggml_tensor * op) {
    if (!init()) return false;
    const ggml_tensor * q = op->src[0], * k = op->src[1], * v = op->src[2], * m = op->src[3];
    const char * why = nullptr; float p[3]; memcpy(p, op->op_params, sizeof p);
    const int64_t kvh = k->ne[2], nq = q->ne[2];
    if (op->src[4] || op->src[5]) why = "sinks/rel";
    else if (!m || m->type != GGML_TYPE_F16 || m->ne[2] != 1 || m->ne[3] != 1) why = "mask";
    else if (p[1] != 0.0f || p[2] != 0.0f) why = "alibi/softcap";                                  // no ALiBi, no softcap
    else if (q->type != GGML_TYPE_F32 || q->ne[3] != 1 || op->type != GGML_TYPE_F32) why = "q type";
    else if (kvh < 1 || kvh > PL || PL % kvh || k->ne[3] != 1 || v->ne[2] != kvh || v->ne[1] != k->ne[1] || q->ne[0] != k->ne[0] || v->ne[0] != k->ne[0]) why = "kv shape (kv heads must divide 8)";
    else if (nq % kvh || nq / kvh > PG * (PL / kvh)) why = "q heads per kv head (at most 32 / kv heads)";
    else if (node_hd(k) < 0) why = "head dim (no program set: 64, 128, or 64 padded to 128 by turbo)";
    else if (is_turbo(k->type) != is_turbo(v->type)) why = "mixed turbo / plain K, V";
    else for (const ggml_tensor * t : { k, v })
        if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16 && !ggml_get_type_traits(t->type)->to_float) why = "kv type";
    if (!why && (k->ne[1] < A().min_kv || k->ne[1] > A().max_kv)) why = "n_kv range";
    if (why && verbose()) {
        static std::map<std::string, int> seen; if (seen[why]++ < 2)
            G6LOG("attention stays on CPU (%s): q [%lld %lld %lld] %s k [%lld %lld %lld %lld] %s v %s mask %s [%lld %lld %lld]\n", why,
                  (long long) q->ne[0], (long long) q->ne[1], (long long) q->ne[2], ggml_type_name(q->type), (long long) k->ne[0], (long long) k->ne[1],
                  (long long) k->ne[2], (long long) k->ne[3], ggml_type_name(k->type), ggml_type_name(v->type), m ? ggml_type_name(m->type) : "-",
                  m ? (long long) m->ne[0] : 0LL, m ? (long long) m->ne[1] : 0LL, m ? (long long) m->ne[2] : 0LL);
    }
    if (why && strcmp(why, "n_kv range"))                       // too few cached tokens for the NPU is a setting (G6NPU_ATTN_MIN), the rest is not
        no_npu("attention (%s): %s, q [%lld %lld %lld], k [%lld %lld %lld] %s, v %s", op->name, why, (long long) q->ne[0], (long long) q->ne[1], (long long) q->ne[2],
               (long long) k->ne[0], (long long) k->ne[1], (long long) k->ne[2], ggml_type_name(k->type), ggml_type_name(v->type));
    return !why;
}
void plain(const ggml_tensor * op) {                         // SOFT_MAX with a mask = attention without flash attention: no NPU program
    if (op->src[1] && init()) no_npu("attention (%s) without flash attention: start llama.cpp with -fa on", op->name);
}
void check(const ggml_tensor * dst, int hd) {                // G6NPU_ATTN_CHECK=n: exact f32 attention over the original cache rows
    const ggml_tensor * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * msk = dst->src[3];   // for the first n nodes
    float scale; memcpy(&scale, dst->op_params, sizeof scale);
    const int64_t n_kv = k->ne[1], n_tok = q->ne[1]; const int DP = (int) q->ne[0], kvh = (int) k->ne[2], mg = (int) (q->ne[2] / k->ne[2]);
    std::vector<float> K((size_t) n_kv * DP), V((size_t) n_kv * DP), sc(n_kv), o(DP);
    double worst = 1, sum = 0; long n = 0;
    for (int h = 0; h < kvh; ++h) {
        for (int64_t c = 0; c < n_kv; ++c) for (int w = 0; w < 2; ++w) {
            const ggml_tensor * t = w ? v : k; const char * p = (const char *) t->data + c * t->nb[1] + h * t->nb[2]; float * y = (w ? V : K).data() + c * DP;
            if (t->type == GGML_TYPE_F32) memcpy(y, p, DP * 4); else if (t->type == GGML_TYPE_F16) for (int i = 0; i < DP; ++i) y[i] = GGML_FP16_TO_FP32(((const ggml_fp16_t *) p)[i]);
            else ggml_get_type_traits(t->type)->to_float(p, y, DP);
        }
        for (int64_t t = 0; t < n_tok; ++t) for (int g = 0; g < mg; ++g) {
            const float * qs = (const float *) ((const char *) q->data + t * q->nb[1] + (h * mg + g) * q->nb[2]);
            const ggml_fp16_t * mr = (const ggml_fp16_t *) ((const char *) msk->data + t * msk->nb[1]);
            float mx = -INFINITY;
            for (int64_t c = 0; c < n_kv; ++c) { float d = 0; for (int i = 0; i < DP; ++i) d += qs[i] * K[c * DP + i]; sc[c] = d * scale + GGML_FP16_TO_FP32(mr[c]); mx = std::max(mx, sc[c]); }
            double l = 0; std::fill(o.begin(), o.end(), 0.0f);
            for (int64_t c = 0; c < n_kv; ++c) { const float e = std::exp(sc[c] - mx); l += e; for (int i = 0; i < DP; ++i) o[i] += e * V[c * DP + i]; }
            const float * gp = (const float *) ((const char *) dst->data + t * dst->nb[2] + (h * mg + g) * dst->nb[1]);
            float ref[128], got[128]; for (int i = 0; i < DP; ++i) { ref[i] = (float) (o[i] / l); got[i] = gp[i]; }
            if (is_turbo(k->type)) { tw_inv(ref, DP); tw_inv(got, DP); }   // compare the real dims (a padded 64-dim head drops the rest)
            double ab = 0, aa = 0, bb = 0; for (int i = 0; i < hd; ++i) { ab += (double) ref[i] * got[i]; aa += (double) ref[i] * ref[i]; bb += (double) got[i] * got[i]; }
            const double cs = ab / (std::sqrt(aa * bb) + 1e-30); worst = std::min(worst, cs); sum += cs; ++n;
        }
    }
    fprintf(stderr, "[g6npu] attention check %s n_kv %lld tokens %lld: cos vs exact f32 over the cache rows (%d real dims) worst %.6f mean %.6f\n",
            dst->name, (long long) n_kv, (long long) n_tok, hd, worst, sum / n);
}
void run(ggml_tensor * dst) {
    st & a = A(); const double t0 = now_ms(); ++a.n_nodes;
    const ggml_tensor * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * msk = dst->src[3];
    float scale; memcpy(&scale, dst->op_params, sizeof scale);
    const int64_t n_kv = k->ne[1], n_tok = q->ne[1]; const int DP = (int) q->ne[0];
    const bool turbo = is_turbo(k->type);
    if (turbo && DP == 128 && a.turbo64 < 0) {               // once: a padded 64-dim head has nothing outside 64 dims after R^T
        float in = 0, out = 0, x[128];
        for (int64_t j = 0; j < q->ne[2]; ++j) { memcpy(x, (const char *) q->data + j * q->nb[2], DP * 4); tw_inv(x, DP); for (int i = 0; i < DP; ++i) (i < 64 ? in : out) += x[i] * x[i]; }
        a.turbo64 = out <= 1e-6f * (in + out) + 1e-20f;
        if (!a.turbo64 && !a.ps[1].on) GGML_ABORT("g6npu attention: q has %.3g%% of its energy outside 64 dims (a real 128-dim head) and there are no head-dim-128 programs", 100.0 * out / (in + out));
    }
    const int hd = node_hd(k); GGML_ASSERT(hd > 0);
    watch(k); layer & L = a.layers[k->data];
    if (L.segs.empty()) { L.hd = hd; L.set = hd == 64 ? 0 : 1; L.kvh = (int) k->ne[2]; }
    GGML_ASSERT(L.hd == hd && L.kvh == k->ne[2]);
    pset & ps = a.ps[L.set];
    { const double t = now_ms(); sync(L, k, v, n_kv, n_tok); a.t_sync += now_ms() - t; }
    const int kvh = L.kvh, lpk = PL / kvh, mg = (int) (q->ne[2] / kvh);   // lanes per kv head, q heads per kv head
    const int tv = n_tok > 1, T = tv ? TB : 1, R = T * PG, nseg = (int) ((n_kv + SEG - 1) / SEG);
    const bool collapse = turbo && DP == 128 && hd == 64;
    a.M.resize((size_t) PL * R); a.L.resize((size_t) PL * R); a.O.resize((size_t) PL * R * hd);
    for (int64_t t0b = 0; t0b < n_tok; t0b += T) {
        const int nt = (int) std::min<int64_t>(T, n_tok - t0b);
        float * qb = (float *) ps.q[tv]->host;               // q rows: [lane][token * PG + row][hd], scaled
        for (int l = 0; l < PL; ++l) for (int r = 0; r < R; ++r) {
            float * o = qb + ((size_t) l * R + r) * hd; const int tt = r / PG, g = (l % lpk) * PG + r % PG, h = l / lpk;
            if (tt >= nt || g >= mg) { memset(o, 0, hd * 4); continue; }
            const float * s = (const float *) ((const char *) q->data + (t0b + tt) * q->nb[1] + (h * mg + g) * q->nb[2]);
            float x[128];
            if (collapse) tw128_in(s, x);
            else { memcpy(x, s, DP * 4); if (turbo) tw_inv(x, DP); h_fwd(x, hd); }
            for (int i = 0; i < hd; ++i) o[i] = x[i] * scale;
        }
        dcclean(qb, (size_t) PL * R * hd * 4);
        std::fill(a.M.begin(), a.M.end(), -INFINITY); std::fill(a.L.begin(), a.L.end(), 0.0f); std::fill(a.O.begin(), a.O.end(), 0.0f);
        for (int si = 0; si < nseg; ++si) {
            const int64_t c0 = (int64_t) si * SEG, len = std::min<int64_t>(SEG, n_kv - c0);
            int b = 0; while (BK[b] < len || !ps.g[tv][b]) ++b;
            // per token: visible prefix p of this chunk (llama.cpp's mask is 0 / -inf; a single sequence gives 0..p visible)
            const double tm = now_ms(); int32_t pv[TB]; bool any = false, full = len == BK[b];
            for (int tt = 0; tt < nt; ++tt) {
                const ggml_fp16_t * mr = (const ggml_fp16_t *) ((const char *) msk->data + (t0b + tt) * msk->nb[1]) + c0;
                int64_t p = 0; while (p < len && mr[p] == 0) ++p;          // fp16 +0 = 0x0000
                for (int64_t j = p; j < len && p >= 0; ++j) if (GGML_FP16_TO_FP32(mr[j]) > -30000.0f) p = -1;   // not a prefix
                pv[tt] = (int32_t) p; any |= p != 0; full &= p == len;
            }
            if (!any) { ++a.n_skip; a.t_mask += now_ms() - tm; continue; }   // nothing visible for any token: no call
            g6_buf * mb = mask_buf(tv, b, full);
            if (!full) {                                     // rewrite only what changed since this buffer's last use
                float * mf = (float *) mb->host; std::vector<int32_t> & cur = a.mrow[tv][b];
                for (int r = 0; r < R; ++r) {
                    const int tt = r / PG; if (tt >= nt) continue;  // padding rows (q = 0): outputs ignored
                    float * o = mf + (size_t) r * BK[b]; const int32_t p = pv[tt];
                    if (p >= 0 && cur[r] >= 0) {
                        if (p == cur[r]) continue;
                        const int32_t lo = std::min(p, cur[r]), hi = std::max(p, cur[r]); const float v = p > cur[r] ? 0.0f : -30000.0f;
                        for (int32_t j = lo; j < hi; ++j) o[j] = v;
                        dcclean(o + lo, (size_t) (hi - lo) * 4);
                    } else {                                 // irregular row (or after one): write it whole
                        const ggml_fp16_t * mr = (const ggml_fp16_t *) ((const char *) msk->data + (t0b + tt) * msk->nb[1]) + c0;
                        if (p >= 0) { for (int32_t j = 0; j < p; ++j) o[j] = 0.0f; for (int j = p; j < BK[b]; ++j) o[j] = -30000.0f; }
                        else { for (int64_t j = 0; j < len; ++j) { const float x = GGML_FP16_TO_FP32(mr[j]); o[j] = x < -30000.0f ? -30000.0f : x; }
                               for (int j = (int) len; j < BK[b]; ++j) o[j] = -30000.0f; }
                        dcclean(o, (size_t) BK[b] * 4);
                    }
                    cur[r] = p;
                }
            }
            a.t_mask += now_ms() - tm;
            seg * s = L.segs[si];
            void * gp = ps.g[tv][b]; g6_buf * in[2 + 4 * PL]; int ni = 0; in[ni++] = ps.q[tv];
            if (!tv && ps.l[b] && kvh == PL) {               // lanes program: the whole head-major segments, lane = kv head
                gp = ps.l[b]; for (int w = 0; w < 4; ++w) in[ni++] = s->hm[w]; ++a.n_lanes;
            } else {
                if (!s->v[b][0][0]) for (int w = 0; w < 4; ++w) for (int h = 0; h < kvh; ++h) {
                    s->v[b][w][h] = g6_view(S().dev, s->hm[w], h * arr_bytes(w, BSEG, ps), arr_bytes(w, b, ps)); GGML_ASSERT(s->v[b][w][h]); }
                for (int w = 0; w < 4; ++w) for (int l = 0; l < PL; ++l) in[ni++] = s->v[b][w][l / lpk];   // a kv head's buffers feed each of its lanes
            }
            in[ni++] = mb; g6_buf * out[2] = { ps.o[tv], ps.ml[tv] };
            const double tn = now_ms();
            dsb(); const double ts0 = now_ms(); void * rq = g6_submit(S().dev, gp, in, ni, out, 2); GGML_ASSERT(rq && "g6npu: attention submit");
            static const bool bprof = getenv("G6NPU_PROF") != nullptr;
            if (bprof) {                                         // per bucket: wall, submit, vendor submitted->completed / firmware / TPU work
                const double ts1 = now_ms(); double vt[3]; GGML_ASSERT(g6_wait_timing(rq, vt) == 0 && "g6npu: attention call failed");
                auto & bp = a.bp[L.set][tv][b]; bp.n++; bp.wall += now_ms() - ts0; bp.sub += ts1 - ts0;
                if (vt[0] >= 0) { bp.dev += vt[0]; bp.fw += vt[1]; bp.tpu += vt[2]; bp.nv++; }
            } else GGML_ASSERT(g6_wait(rq) == 0 && "g6npu: attention call failed");
            a.t_npu += now_ms() - tn; ++a.n_calls; ++S().n_calls;
            g6_invalidate(ps.o[tv]); g6_invalidate(ps.ml[tv]);
            const float * os = (const float *) ps.o[tv]->host, * ms = (const float *) ps.ml[tv]->host;
            for (int i = 0; i < PL * R; ++i) {               // log-sum-exp merge (the chunk's e^C 2^-OS factor cancels in O / L)
                const float m = ms[2 * i], l = ms[2 * i + 1]; if (!(l > 0)) continue;
                const float Mn = std::max(a.M[i], m), f0 = std::exp(a.M[i] - Mn), f1 = std::exp(m - Mn);
                float * O = a.O.data() + (size_t) i * hd; const float * oi = os + (size_t) i * hd;
                for (int d = 0; d < hd; ++d) O[d] = O[d] * f0 + oi[d] * f1;
                a.L[i] = a.L[i] * f0 + l * f1; a.M[i] = Mn;
            }
        }
        for (int tt = 0; tt < nt; ++tt) for (int h = 0; h < kvh; ++h) for (int g = 0; g < mg; ++g) {   // dst [DP, q heads, n_tok]
            const int i = (h * lpk + g / PG) * R + tt * PG + g % PG; const float inv = a.L[i] > 0 ? 1.0f / a.L[i] : 0.0f;
            float * o = (float *) ((char *) dst->data + (t0b + tt) * dst->nb[2] + (h * mg + g) * dst->nb[1]);
            float x[128] = {}; const float * O = a.O.data() + (size_t) i * hd; for (int d = 0; d < hd; ++d) x[d] = O[d] * inv;
            if (collapse) tw128_out(x, o);                   // back to the basis the graph expects (padding dims = 0 before R)
            else { h_inv(x, hd); if (turbo) tw_fwd(x, DP); memcpy(o, x, DP * 4); }
        }
    }
    a.t_all += now_ms() - t0;
    static int nchk = getenv("G6NPU_ATTN_CHECK") ? atoi(getenv("G6NPU_ATTN_CHECK")) : 0;
    if (nchk > 0) { --nchk; check(dst, hd); }
}
} // namespace att
