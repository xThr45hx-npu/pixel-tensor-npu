// Loading, using and freeing models one after the other in ONE process, the way an app does: the answers must be those of a fresh process, and
// the memory must come back. Issue #7: the llama.cpp backend kept its NPU copies, so memory ran out and the next model could get the old weights.
//   ggml_switch_test <rounds> <tokens> <n_ctx> <model.gguf> [more.gguf ...]      models are used in turn; first use of each = its reference
//   KEEP=1: keep one model loaded while another is used (two at once)            NEWCTX=n: n contexts per loaded model
//   Big model files: LLAMA_MMAP_NO_PREFETCH=1 (llama/patches/mmap-no-prefetch.patch), or Android may kill the app while the file is read.
//   ONLY=1: print the text of each model and stop (compare it with another process)
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <map>
#include <string>
#include <unistd.h>
#include <vector>
static long meminfo(const char * key) { FILE * f = fopen("/proc/meminfo", "r"); char l[128]; long v = 0; while (f && fgets(l, sizeof l, f)) if (!strncmp(l, key, strlen(key))) { v = atol(l + strlen(key) + 1); break; } if (f) fclose(f); return v / 1024; }
static double dmabuf_mb() {                                    // all dma-bufs of the phone, needs root (-1: not readable)
    DIR * d = opendir("/sys/kernel/dmabuf/buffers"); if (!d) return -1; double t = 0; int n = 0;
    while (dirent * e = readdir(d)) { if (e->d_name[0] == '.') continue; char p[300]; snprintf(p, sizeof p, "/sys/kernel/dmabuf/buffers/%s/size", e->d_name); FILE * f = fopen(p, "r"); double v; if (f) { if (fscanf(f, "%lf", &v) == 1) { t += v; ++n; } fclose(f); } }
    closedir(d); return n ? t / 1048576 : -1;
}
static double settled_mb() { double a = dmabuf_mb(); for (int i = 0; i < 8; ++i) { usleep(500000); const double b = dmabuf_mb(); if (b > a - 1) return b; a = b; } return a; }   // without root the service gives large models back a moment later
static std::string answer(llama_model * m, int n_ctx, int n_gen) {
    const llama_vocab * vo = llama_model_get_vocab(m); llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx; cp.n_batch = 512; cp.n_threads = cp.n_threads_batch = 4; cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    llama_context * c = llama_init_from_model(m, cp); if (!c) { fprintf(stderr, "no context\n"); exit(2); }
    const char * q = "The capital of France is Paris. The capital of Italy is Rome. A short story about a lighthouse keeper and his cat:\n";
    std::vector<llama_token> t(256); t.resize(llama_tokenize(vo, q, (int) strlen(q), t.data(), (int) t.size(), true, true)); std::string out;
    llama_batch b = llama_batch_get_one(t.data(), (int) t.size()); llama_token id;
    for (int i = 0; i < n_gen; ++i) {
        if (llama_decode(c, b)) { fprintf(stderr, "decode failed\n"); exit(3); }
        const float * lg = llama_get_logits_ith(c, -1); id = 0; for (int k = 1; k < llama_vocab_n_tokens(vo); ++k) if (lg[k] > lg[id]) id = k;
        if (llama_vocab_is_eog(vo, id)) break;
        char p[64]; const int n = llama_token_to_piece(vo, id, p, sizeof p, 0, true); if (n > 0) out.append(p, n);
        b = llama_batch_get_one(&id, 1);
    }
    llama_free(c); return out;
}
int main(int argc, char ** argv) {
    if (argc < 5) { fprintf(stderr, "usage: %s <rounds> <tokens> <n_ctx> <model.gguf> ...\n", argv[0]); return 1; }
    const int rounds = atoi(argv[1]), n_gen = atoi(argv[2]), n_ctx = atoi(argv[3]); std::vector<std::string> files(argv + 4, argv + argc);
    if (!getenv("LOG")) llama_log_set([](ggml_log_level l, const char * s, void *) { if (l >= GGML_LOG_LEVEL_WARN && l != GGML_LOG_LEVEL_CONT) fputs(s, stderr); }, nullptr);
    llama_backend_init(); const bool keep = getenv("KEEP") != nullptr; const int nctx = getenv("NEWCTX") ? atoi(getenv("NEWCTX")) : 1;
    std::map<std::string, std::string> ref; int bad = 0; llama_model_params mp = llama_model_default_params(); mp.use_extra_bufts = false;
    llama_model * held = keep ? llama_model_load_from_file(files[0].c_str(), mp) : nullptr;
    printf("start: %ld MB available, dma-buf %.0f MB\n", meminfo("MemAvailable"), dmabuf_mb());
    for (int r = 0; r < rounds; ++r) for (size_t k = keep; k < files.size(); ++k) {
        llama_model * m = llama_model_load_from_file(files[k].c_str(), mp); if (!m) return 2;
        const char * nm = strrchr(files[k].c_str(), '/'); nm = nm ? nm + 1 : files[k].c_str();
        for (int c = 0; c < nctx; ++c) for (int h = 0; h <= (int) keep; ++h) {
            const std::string & f = h ? files[0] : files[k]; const std::string a = answer(h ? held : m, n_ctx, n_gen);
            if (getenv("ONLY")) { printf("%s\n", a.c_str()); continue; }
            const bool first = !ref.count(f), same = first || ref[f] == a; if (first) ref[f] = a; bad += !same;
            printf("round %d %s%s: %s | \"%.60s\"\n", r + 1, h ? "(held) " : "", h ? "" : nm, first ? "first" : same ? "same" : "DIFFERENT", a.c_str());
        }
        const double used = dmabuf_mb(); llama_model_free(m); const double left = settled_mb();
        printf("        in use: dma-buf %.0f MB; freed: %ld MB available, dma-buf %.0f MB\n", used, meminfo("MemAvailable"), left); fflush(stdout);
    }
    if (held) llama_model_free(held);
    llama_backend_free(); printf("end: %ld MB available, dma-buf %.0f MB\n%s\n", meminfo("MemAvailable"), dmabuf_mb(), bad ? "FAILED: answers changed" : "answers: ok"); return bad ? 4 : 0;
}
