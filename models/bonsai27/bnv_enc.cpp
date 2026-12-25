// bnv_enc — the picture encoder of Bonsai-27B as its own short-lived process: PNG / JPEG on stdin -> rows for the 27B on stdout.
//   bnv_enc MMPROJ [cpu|gpu] [max_tokens] [threads]
// Built CPU only (build.sh). With -DBNV_GPU and the Vulkan ggml it can use the GPU, but this graph hung our phone's GPU until a reboot, so that needs BNV_GPU_OK=1.
// = llama.cpp's Qwen3-VL picture graph (tools/mtmd/clip.cpp) on the CPU, or on the phone's GPU (ggml-vulkan straight on the vendor driver). No text model is loaded.
// Why a process: the server is root and holds the 27B. Here an unknown file is decoded after the root rights are gone, a crash or a hang of the GPU driver costs one request, and all memory is
// free again when it ends.
// stdout: BnvHead, then n * dim floats. Exit 0 = ok, 10 = the picture is bad, 11 = the encoder failed (the caller may try the CPU). stderr: text for the log.
// Tests (env): BNV_LOG=1 all messages; BNV_TRACE=1 one graph step at a time with its time; BNV_REFOUT=f / BNV_REFIN=f write / compare samples of every step; BNV_STOP=n end after n steps;
//              BNV_STEP_S=s give up when one step takes longer; BNV_FA=0|1 flash attention off / on; BNV_SAVE=f the pixels after resizing (PPM); BNV_LLAMA_RESIZE=1 llama.cpp's own resizing
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <atomic>
#include <chrono>
#include <thread>
#include <stdexcept>
#include <unistd.h>
#include <grp.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include "ggml.h"
#include "ggml-backend.h"
#include "clip.h"
#include "clip-impl.h"
#include "clip-model.h"
#include "mtmd-image.h"
#include "img_head.h"
#include "bnv_proto.h"
#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_STATIC
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_NO_STDIO
#define STBI_MAX_DIMENSIONS IMG_MAX_SIDE
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-function"
#include "stb/stb_image.h"
#pragma clang diagnostic pop

static double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static bool put(const void * p, size_t n) { const char * c = (const char *) p; while (n) { ssize_t w = write(1, c, n); if (w <= 0) return false; c += w; n -= (size_t) w; } return true; }
[[noreturn]] static void fail(int code, const char * msg) { BnvHead h = {}; memcpy(h.magic, "BNVE", 4); snprintf(h.msg, sizeof h.msg, "%s", msg); put(&h, sizeof h); fprintf(stderr, "[bnv_enc] %s\n", msg); _exit(code); }

// ---- the file: rights away, read, check, decode, turn upright
static void drop_root(const char * like) {                       // become the owner of the model file (the Termux user)
    if (getuid() != 0) return;
    struct stat st; if (stat(like, &st) || st.st_uid == 0) return;
    if (setgroups(0, nullptr) || setgid(st.st_gid) || setuid(st.st_uid) || getuid() == 0) fail(11, "could not give up the root rights");
}
static int exif_turn(const uint8_t * p, size_t n) {              // EXIF orientation 1..8 (phones store a portrait photo lying down); 1 = as it is
    for (size_t o = 2; o + 4 <= n && p[o] == 0xFF && p[o + 1] != 0xDA;) {
        const size_t l = (size_t) p[o + 2] << 8 | p[o + 3]; if (l < 2 || o + 2 + l > n) return 1;
        if (p[o + 1] == 0xE1 && l >= 16 && !memcmp(p + o + 4, "Exif\0\0", 6)) {
            const uint8_t * t = p + o + 10; const size_t tn = l - 8; const bool le = t[0] == 'I';
            auto u16 = [&](size_t a) { return le ? t[a] | t[a + 1] << 8 : t[a] << 8 | t[a + 1]; };
            auto u32 = [&](size_t a) { return le ? (uint32_t) u16(a) | (uint32_t) u16(a + 2) << 16 : (uint32_t) u16(a) << 16 | (uint32_t) u16(a + 2); };
            const size_t d = u32(4); if (d > tn || tn - d < 2) return 1;
            const int k = u16(d); for (int i = 0; i < k; ++i) { const size_t e = d + 2 + (size_t) i * 12; if (e + 12 > tn) return 1; if (u16(e) == 0x0112) { const int v = u16(e + 8); return v >= 1 && v <= 8 ? v : 1; } }
            return 1; }
        o += 2 + l; }
    return 1;
}
static void decode(const std::vector<uint8_t> & f, clip_image_u8 & img) {
    ImgHead h; if (const char * e = img_head(f.data(), f.size(), &h)) fail(10, e);
    struct rlimit rl, r0; getrlimit(RLIMIT_DATA, &r0); rl = r0; rl.rlim_cur = 1000u << 20; setrlimit(RLIMIT_DATA, &rl);   // a file that unpacks to more than its header says ends here, not in the phone's memory
    int w, ht, c; uint8_t * px = stbi_load_from_memory(f.data(), (int) f.size(), &w, &ht, &c, h.type == 1 ? 4 : 3);
    if (!px) { const std::string m = std::string("cannot decode the picture: ") + (stbi_failure_reason() ? stbi_failure_reason() : "?"); fail(10, m.c_str()); }
    if (w != h.w || ht != h.h) fail(10, "the picture's size does not match its header");
    const int t = h.type == 2 ? exif_turn(f.data(), f.size()) : 1; const bool sw = t >= 5; const int W = sw ? ht : w, H = sw ? w : ht; img.set_size({ W, H }, false);
    for (int y = 0; y < ht; ++y) for (int x = 0; x < w; ++x) {
        const size_t i = (size_t) y * w + x; std::array<uint8_t, 3> v;
        if (h.type == 1) { const uint8_t * q = px + i * 4; const int a = q[3]; for (int k = 0; k < 3; ++k) v[k] = (uint8_t) ((q[k] * a + 255 * (255 - a) + 127) / 255); }   // transparent = white paper
        else { const uint8_t * q = px + i * 3; v = { q[0], q[1], q[2] }; }
        int X = x, Y = y;
        switch (t) { case 2: X = w - 1 - x; break; case 3: X = w - 1 - x; Y = ht - 1 - y; break; case 4: Y = ht - 1 - y; break; case 5: X = y; Y = x; break; case 6: X = ht - 1 - y; Y = x; break; case 7: X = ht - 1 - y; Y = w - 1 - x; break; case 8: X = y; Y = w - 1 - x; break; }
        img.set_pixel(X, Y, v); }
    stbi_image_free(px); setrlimit(RLIMIT_DATA, &r0);
}

// ---- one step at a time (tests)
struct Step { char name[48]; int32_t op, type; int64_t ne[4]; double ss; float v[3][512]; int32_t nv; };
static struct { bool on = false; FILE * out = nullptr, * in = nullptr; int stop = 0, n = 0; double t0 = 0, sum = 0, worst = 0; std::atomic<double> since{ 0 }; std::string cur; } g_tr;
static bool step_cb(ggml_tensor * t, bool ask, void *) {
    const bool view = t->op == GGML_OP_NONE || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE;
    if (ask) { if (view) return false; g_tr.cur = std::string(ggml_op_name(t->op)) + " " + t->name; g_tr.t0 = now_ms(); g_tr.since = g_tr.t0; fprintf(stderr, "[step %4d] %-14s %-28s [%5d %5d %4d %3d] %-5s <- %s x %s ", g_tr.n, ggml_op_name(t->op), t->name,
        (int) t->ne[0], (int) t->ne[1], (int) t->ne[2], (int) t->ne[3], ggml_type_name(t->type), t->src[0] ? ggml_type_name(t->src[0]->type) : "-", t->src[1] ? ggml_type_name(t->src[1]->type) : "-"); fflush(stderr); return true; }
    const double ms = now_ms() - g_tr.t0; g_tr.since = 0; g_tr.sum += ms; Step s = {}; snprintf(s.name, sizeof s.name, "%s", t->name); s.op = t->op; s.type = t->type; for (int i = 0; i < 4; ++i) s.ne[i] = t->ne[i];
    double rel = -1;
    if (t->type == GGML_TYPE_F32 && ggml_is_contiguous(t)) {
        const size_t n = ggml_nelements(t), k = n < 512 ? n : 512; s.nv = (int) k; const size_t at[3] = { 0, (n - k) / 2, n - k }; for (int j = 0; j < 3; ++j) ggml_backend_tensor_get(t, s.v[j], at[j] * 4, k * 4);
        for (int j = 0; j < 3; ++j) for (size_t i = 0; i < k; ++i) s.ss += (double) s.v[j][i] * s.v[j][i];
        if (g_tr.in) { Step r; if (fread(&r, sizeof r, 1, g_tr.in) == 1) { if (strcmp(r.name, s.name) || r.op != s.op || memcmp(r.ne, s.ne, sizeof r.ne)) { fprintf(stderr, "\n[other step in the reference: %s]\n", r.name); return false; }
            double e = 0, b = 0; for (int j = 0; j < 3; ++j) for (size_t i = 0; i < k; ++i) { const double d = (double) s.v[j][i] - r.v[j][i]; e += d * d; b += (double) r.v[j][i] * r.v[j][i]; } rel = sqrt(e / (b + 1e-30)); if (!(rel <= g_tr.worst)) g_tr.worst = rel; } }
        if (g_tr.out) fwrite(&s, sizeof s, 1, g_tr.out);
    }
    fprintf(stderr, "%8.2f ms", ms); if (rel >= 0 || rel != rel) fprintf(stderr, "  off %.2e%s", rel, !(rel < 0.05) ? "  <<<<" : ""); fputc('\n', stderr); ++g_tr.n; return !(g_tr.stop && g_tr.n >= g_tr.stop);
}
static void quiet(ggml_log_level l, const char * t, void *) { if (l == GGML_LOG_LEVEL_ERROR) fputs(t, stderr); }

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: bnv_enc MMPROJ [cpu|gpu] [max_tokens] [threads] < picture > rows\n"); return 2; }
    const bool gpu = argc > 2 && !strcmp(argv[2], "gpu"); const int maxt = argc > 3 ? atoi(argv[3]) : 576, nth = argc > 4 ? atoi(argv[4]) : 4; if (maxt < 16 || maxt > 4096) return 2;
#ifndef BNV_GPU
    if (gpu) fail(11, "this encoder is the CPU build");
#else
    if (gpu && !getenv("BNV_GPU_OK")) fail(11, "the GPU is off: it hung on this graph until a reboot (BNV_GPU_OK=1 to try anyway)");
#endif
    drop_root(argv[1]); const double t0 = now_ms();
    std::vector<uint8_t> f; { uint8_t b[65536]; ssize_t k; while ((k = read(0, b, sizeof b)) > 0) { f.insert(f.end(), b, b + k); if (f.size() > IMG_MAX_FILE) fail(10, "the picture file is larger than 20 MB"); } }
    try {
        clip_image_u8 img; decode(f, img); std::vector<uint8_t>().swap(f); const double t1 = now_ms();
        if (!getenv("BNV_LOG")) { ggml_log_set(quiet, nullptr); mtmd_log_set(quiet, nullptr); }
        clip_context_params p = {}; p.use_gpu = gpu; p.flash_attn_type = getenv("BNV_FA") ? (clip_flash_attn_type) atoi(getenv("BNV_FA")) : CLIP_FLASH_ATTN_TYPE_AUTO; p.image_min_tokens = -1; p.image_max_tokens = maxt; p.warmup = false;   // no warm-up: the buffers get the size this picture needs
        if (getenv("BNV_TRACE")) { p.cb_eval = step_cb; g_tr.on = true; if (getenv("BNV_REFOUT")) g_tr.out = fopen(getenv("BNV_REFOUT"), "wb"); if (getenv("BNV_REFIN")) g_tr.in = fopen(getenv("BNV_REFIN"), "rb"); if (getenv("BNV_STOP")) g_tr.stop = atoi(getenv("BNV_STOP")); }
        clip_ctx * c = clip_init(argv[1], p).ctx_v; if (!c) fail(11, "cannot load the picture model"); const double t2 = now_ms();
        clip_hparams & hp = const_cast<clip_hparams &>(*clip_get_hparams(c)); if (!getenv("BNV_LLAMA_RESIZE")) { hp.image_resize_algo = RESIZE_ALGO_BICUBIC_PILLOW; hp.image_resize_pad = PAD_NONE; }   // as the model was trained; llama.cpp's point-sampled bilinear breaks up small text in large photos
        clip_image_f32_batch bt; { mtmd_image_preproc_out o = mtmd_image_preprocessor_dyn_size(c).preprocess(img); bt.entries = std::move(o.entries); } img = clip_image_u8();
        const clip_image_f32 & e0 = bt.entries.at(0); const int n = clip_n_output_tokens(c, &e0), nx = clip_n_output_tokens_x(c, &e0), ny = clip_n_output_tokens_y(c, &e0), dim = clip_n_mmproj_embd(c);
        if (n < 1 || n != nx * ny) fail(11, "unexpected number of picture rows");
        if (const char * sv = getenv("BNV_SAVE")) { FILE * o = fopen(sv, "wb"); if (o) { fprintf(o, "P6\n%d %d\n255\n", e0.nx(), e0.ny()); for (float v : e0.get_ro_buf()) fputc((int) lrintf((v * 0.5f + 0.5f) * 255), o); fclose(o); } }
        if (g_tr.on) { const double lim = 1e3 * (getenv("BNV_STEP_S") ? atof(getenv("BNV_STEP_S")) : 8); std::thread([lim] { for (;;) { usleep(100000); const double s = g_tr.since; if (s > 0 && now_ms() - s > lim) { fprintf(stderr, "\n[STUCK] %s: over %.0f s\n", g_tr.cur.c_str(), lim / 1e3); _exit(12); } } }).detach(); }
        const double t3 = now_ms(); std::vector<float> out((size_t) n * dim); const bool ok = clip_image_batch_encode(c, nth, &bt, out); const double t4 = now_ms();
        if (g_tr.on) { fprintf(stderr, "[trace] %d steps, %.0f ms, largest difference %.2e\n", g_tr.n, g_tr.sum, g_tr.worst); if (g_tr.out) fclose(g_tr.out); if (g_tr.stop && g_tr.n >= g_tr.stop) _exit(0); }
        if (!ok || out.size() != (size_t) n * dim) fail(11, "the picture encoder failed");
        double ss = 0; for (float v : out) ss += (double) v * v; if (!std::isfinite(ss) || ss == 0) fail(11, "the picture encoder returned no usable numbers");
        BnvHead h = {}; memcpy(h.magic, "BNV1", 4); h.n = n; h.nx = nx; h.ny = ny; h.npos = nx > ny ? nx : ny; h.dim = dim; h.ms_decode = (float) (t1 - t0); h.ms_load = (float) (t2 - t1); h.ms_encode = (float) (t4 - t3); h.rms = (float) sqrt(ss / out.size());
        if (!put(&h, sizeof h) || !put(out.data(), out.size() * 4)) _exit(1);
        fprintf(stderr, "[bnv_enc] %s: %d x %d rows, decode %.0f ms, load %.0f ms, resize %.0f ms, encode %.0f ms\n", gpu ? "GPU" : "CPU", nx, ny, t1 - t0, t2 - t1, t3 - t2, t4 - t3);
        if (getenv("BNV_LOG")) { FILE * m = fopen("/proc/self/status", "r"); char l[256]; while (m && fgets(l, sizeof l, m)) if (!strncmp(l, "VmHWM", 5) || !strncmp(l, "VmRSS", 5)) fputs(l, stderr); }
    } catch (const std::exception & e) { fail(11, e.what()); }
    _exit(0);                                                    // the kernel frees everything; the driver's own clean-up is skipped
}
