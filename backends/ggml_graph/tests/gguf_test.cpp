// TEST ONLY: a GGUF through an unmodified llama.cpp and the NPU backend (GGML_BACKEND_PATH).
// gguf_test MODEL.gguf KEY.json: reads the answer that float32 gave (the key of tests/jax_chat.py, made for SmolLM2-360M-Instruct) and has to choose the same next word wherever float32 was clear about it.
// gguf_test MODEL.gguf "text" [words [NEW_KEY.json]]: goes on with the text and prints the words, for any model. With NEW_KEY.json the answer is written down as a key, once, from a run without the NPU backend. CPU ms per word are those of the whole process.
#include <sys/resource.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include "ggml-backend.h"
#include "llama.h"
static std::vector<double> numbers(const std::string & s, const char * key) { std::vector<double> v; size_t p = s.find(std::string("\"") + key + "\""); if (p == std::string::npos) return v; p = s.find('[', p) + 1; while (s[p] != ']') { char * e; v.push_back(strtod(s.c_str() + p, &e)); p = (size_t) (e - s.c_str()); while (s[p] == ',' || s[p] == ' ') ++p; } return v; }
static double now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static double cpu() { rusage u; getrusage(RUSAGE_SELF, &u); return 1e3 * (double) (u.ru_utime.tv_sec + u.ru_stime.tv_sec) + 1e-3 * (double) (u.ru_utime.tv_usec + u.ru_stime.tv_usec); }
int main(int c, char ** v) {
  if (c < 3) return 2; llama_log_set([](ggml_log_level l, const char * t, void *) { if (l >= GGML_LOG_LEVEL_WARN && l != GGML_LOG_LEVEL_CONT) fputs(t, stderr); }, nullptr); ggml_backend_load_all(); const char * save = c > 4 ? v[4] : nullptr; if (!save && !ggml_backend_dev_by_name("G6GRAPH")) { puts("FAILED: the NPU backend is not loaded, this would be the CPU (GGML_BACKEND_PATH?)"); return 7; } llama_model_params mp = llama_model_default_params(); mp.n_gpu_layers = 99; llama_model * m = llama_model_load_from_file(v[1], mp); if (!m) return 3;
  llama_context_params cp = llama_context_default_params(); cp.n_ctx = getenv("ROOM") ? (uint32_t) atoi(getenv("ROOM")) : 512; cp.n_batch = cp.n_ctx; cp.n_ubatch = 512; cp.n_threads = cp.n_threads_batch = save ? 6 : 1; cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED; llama_context * x = llama_init_from_model(m, cp); if (!x) return 4; const llama_vocab * vo = llama_model_get_vocab(m); const int V = llama_vocab_n_tokens(vo);
  std::vector<llama_token> p; std::vector<double> ans, gap; std::ifstream f(v[2]); const bool key = f.good(); if (key) { std::stringstream s; s << f.rdbuf(); for (double t : numbers(s.str(), "prompt")) p.push_back((int) t); ans = numbers(s.str(), "answer"); gap = numbers(s.str(), "gap"); } else { p.resize(strlen(v[2]) + 8); p.resize((size_t) llama_tokenize(vo, v[2], (int) strlen(v[2]), p.data(), (int) p.size(), true, true)); }
  std::string ka, kg; const auto best = [&] { const float * l = llama_get_logits_ith(x, -1); int b = 0; for (int i = 1; i < V; ++i) if (l[i] > l[b]) b = i; if (save) { float two = -1e30f; for (int i = 0; i < V; ++i) if (i != b && l[i] > two) two = l[i]; ka += (ka.empty() ? "" : ", ") + std::to_string(b); char g[32]; snprintf(g, sizeof g, "%s%.2f", kg.empty() ? "" : ", ", l[b] - two); kg += g; } return b; }; double t = now(); if (llama_decode(x, llama_batch_get_one(p.data(), (int) p.size()))) return 5; const int w0 = best(); printf("%zu words read in %.0f ms\n", p.size(), now() - t); int w = w0, hit = 0, all = 0, clear = 0; const int most = key ? (int) ans.size() : c > 3 ? atoi(v[3]) : 32; std::string out; std::vector<double> ms; double c0 = cpu();
  for (int i = 0; i < most; ++i) { if (key) { all += w == (int) ans[(size_t) i]; if (gap[(size_t) i] >= .5) ++clear, hit += w == (int) ans[(size_t) i]; } char b[128]; const int k = llama_token_to_piece(vo, w, b, sizeof b, 0, false); if (k > 0) out.append(b, (size_t) k); if (i == most - 1 || (!key && llama_vocab_is_eog(vo, w))) break; llama_token next = key ? (llama_token) ans[(size_t) i] : w; t = now(); if (llama_decode(x, llama_batch_get_one(&next, 1))) return 6; w = best(); ms.push_back(now() - t); if (i == 1) c0 = cpu(); }
  const double cm = ms.size() > 2 ? (cpu() - c0) / (double) (ms.size() - 2) : 0; std::vector<double> q = ms; for (size_t i = 1; i < q.size(); ++i) for (size_t k = i; k && q[k] < q[k - 1]; --k) std::swap(q[k], q[k - 1]); printf("%s\n%zu words, median %.1f ms each, CPU %.1f ms each\n", out.c_str(), ms.size() + 1, q.empty() ? 0 : q[q.size() / 2], cm); int bad = 0; if (key) { bad = hit < clear; printf("%s: %d of %d clear words as in float32, %d of %d of all words\n", bad ? "FAILED" : "PASS", hit, clear, all, most); }
  if (save) { std::string kp; for (int t2 : p) kp += (kp.empty() ? "" : ", ") + std::to_string(t2); FILE * o = fopen(save, "w"); if (o) { fprintf(o, "{\"prompt\": [%s], \"answer\": [%s], \"gap\": [%s]}\n", kp.c_str(), ka.c_str(), kg.c_str()); fclose(o); } }
  llama_free(x); llama_model_free(m); return bad; }
