// lfm_serve: OpenAI-compatible HTTP server for LFM2.5-8B-A1B on the G6 NPU engine (engine.c), as a drop-in for
// llama-server's chat behaviour: same chat template (chat.c), thinking OFF by default with the <think> token banned, reasoning_effort
// levels (none / minimal 64 / low 256 / medium 1024 / high+ unlimited budget), the LFM2 output split (reasoning_content, content,
// tool_calls), llama.cpp sampler order and launcher defaults (temp 0.2, top_k 80, top_p 0.95, min_p 0.05, repeat 1.05 over 64),
// a chat page at / (webui.html), prompt-prefix reuse across requests (engine snapshots). One request at a time. Context: lfm_ctx_max() tokens.
//   lfm_serve [--host 127.0.0.1] [--port 8102] [--progs DIR] [--pf DIR] [--assets DIR] [--alias NAME] [--template 8b|24b]
#define _GNU_SOURCE
#include <arpa/inet.h>
#include <poll.h>
#include <errno.h>
#include <math.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>
#include "cJSON.h"
#include "chat.h"
#include "engine.h"
#include "tok.h"

#define MAX_HDR (64 * 1024)
#define MAX_BODY (64 * 1024 * 1024)
enum { T_EOT = 124895, T_IM_END = 124900, T_THINK = 124901, T_THINK_END = 124902, T_TC_START = 124905, T_TC_END = 124906 };

static lfm_engine *E; static lfm_tok *TK; static const char *ALIAS = "lfm2.5-8b-a1b"; static int TMPL = 0;   /* chat template: 0 = 8B G6 v2, 1 = 24B (--template 24b) */ static float *WORK; static int NVOC;
static int REUSE = 0;   // 0 canonical (request-deterministic), 1 longest common prefix (--reuse max)

// The chat page (webui.html), served at /. It is one file, uses only this server and keeps its chats in the browser.
#ifndef WEBUI
#define WEBUI "webui.html"
#endif
__asm__(".section .rodata\n.balign 16\nwebui:\n.incbin \"" WEBUI "\"\nwebui_end:\n.byte 0\n.previous\n"); extern const char webui[], webui_end[];
typedef struct { int fd, failed; char method[8], path[1024]; char *body; size_t body_len; char origin[256], host[256]; int auth; } req;
static volatile sig_atomic_t g_stop;
// Who may use this server: programs (they send no Origin header), pages served from this phone (http://localhost or 127.0.0.1, any port) and the
// origins named in LFM_CORS (comma list; "*" = every site). Host has to be an address or localhost: a DNS name there is a web page that pointed its
// own name at this phone (LFM_HOSTS adds names, e.g. a tailnet name). LFM_TOKEN = also ask for "Authorization: Bearer <token>" (/health excepted).
static int in_list(const char *l, const char *s, size_t n) { for (; l && *l;) { while (*l == ',' || *l == ' ') ++l; const size_t k = strcspn(l, ", "); if (k && k == n && !strncasecmp(l, s, n)) return 1; l += k; } return 0; }
static int name_local(const char *h, size_t n) { return (n == 9 && (!strncasecmp(h, "localhost", 9) || !strncmp(h, "127.0.0.1", 9))) || (n == 5 && !strncmp(h, "[::1]", 5)); }
static size_t name_len(const char *h) { if (*h == '[') { const char *e = strchr(h, ']'); return e ? (size_t)(e - h) + 1 : strlen(h); } return strcspn(h, ":/"); }
static int origin_ok(const char *o) {
  if (!*o) return 1; const char *l = getenv("LFM_CORS"); if (l && (!strcmp(l, "*") || in_list(l, o, strlen(o)))) return 1;
  const char *h = !strncasecmp(o, "http://", 7) ? o + 7 : !strncasecmp(o, "https://", 8) ? o + 8 : NULL; return h && name_local(h, name_len(h));
}
static int host_ok(const char *h) {
  const size_t n = name_len(h); char t[64]; struct in_addr a; if (!*h || *h == '[' || name_local(h, n) || in_list(getenv("LFM_HOSTS"), h, n)) return 1;
  if (n >= sizeof t) return 0; memcpy(t, h, n); t[n] = 0; return inet_pton(AF_INET, t, &a) == 1;
}
static int send_all(req *r, const void *buf, size_t n) {
  if (r->failed) return -1; const char *p = buf;
  while (n) { ssize_t w = send(r->fd, p, n, MSG_NOSIGNAL); if (w < 0) { if (errno == EINTR && !g_stop) continue; r->failed = 1; return -1; } p += w; n -= (size_t)w; }
  return 0;
}
static int sendf(req *r, const char *fmt, ...) { char *s = NULL; va_list ap; va_start(ap, fmt); int n = vasprintf(&s, fmt, ap); va_end(ap); if (n < 0) return -1; int rc = send_all(r, s, (size_t)n); free(s); return rc; }
static const char *status_text(int s) { switch (s) { case 200: return "OK"; case 204: return "No Content"; case 400: return "Bad Request"; case 401: return "Unauthorized"; case 403: return "Forbidden"; case 404: return "Not Found"; case 411: return "Length Required"; case 413: return "Payload Too Large"; case 500: return "Internal Server Error"; default: return "Error"; } }
static void send_head(req *r, int status, const char *ctype, long len, const char *extra) {
  sendf(r, "HTTP/1.1 %d %s\r\nServer: lfm_serve\r\nConnection: close\r\n", status, status_text(status));
  if (r->origin[0] && origin_ok(r->origin)) sendf(r, "Access-Control-Allow-Origin: %s\r\nVary: Origin\r\n", r->origin);
  if (extra) send_all(r, extra, strlen(extra)); if (ctype) sendf(r, "Content-Type: %s\r\n", ctype); if (len >= 0) sendf(r, "Content-Length: %ld\r\n", len); send_all(r, "\r\n", 2);
}
static void send_json(req *r, int status, cJSON *j) { char *s = cJSON_PrintUnformatted(j); size_t n = strlen(s); send_head(r, status, "application/json; charset=utf-8", (long)n, NULL); send_all(r, s, n); free(s); }
static void send_err(req *r, int status, const char *fmt, ...) {
  char msg[2048]; va_list ap; va_start(ap, fmt); vsnprintf(msg, sizeof msg, fmt, ap); va_end(ap); fprintf(stderr, "[serve] %d %s %s: %s\n", status, r->method, r->path, msg);
  cJSON *j = cJSON_CreateObject(), *e = cJSON_AddObjectToObject(j, "error"); cJSON_AddNumberToObject(e, "code", status); cJSON_AddStringToObject(e, "message", msg);
  cJSON_AddStringToObject(e, "type", status >= 500 ? "server_error" : "invalid_request_error"); send_json(r, status, j); cJSON_Delete(j);
}
static void sse(req *r, cJSON *j) { char *s = cJSON_PrintUnformatted(j); sendf(r, "data: %s\n\n", s); free(s); }
static int read_request(req *r) {
  char *buf = malloc(MAX_HDR + 1); size_t n = 0; char *end = NULL;
  struct timespec t0, t1; clock_gettime(CLOCK_MONOTONIC, &t0);
  #define LATE(s) (clock_gettime(CLOCK_MONOTONIC, &t1), t1.tv_sec - t0.tv_sec > (s))
  while (!end) { if (n >= MAX_HDR) { free(buf); return 413; } ssize_t k = recv(r->fd, buf + n, MAX_HDR - n, 0); if (k <= 0 || LATE(10)) { free(buf); return -1; } n += (size_t)k; buf[n] = 0; end = strstr(buf, "\r\n\r\n"); }
  const size_t hlen = (size_t)(end - buf) + 4; if (sscanf(buf, "%7s %1023s", r->method, r->path) < 2) { free(buf); return 400; }
  long clen = -1; const char *tok = getenv("LFM_TOKEN"); if (tok && !*tok) tok = NULL; r->auth = !tok;
  for (char *line = strstr(buf, "\r\n") + 2; line < end;) { char *nl = strstr(line, "\r\n"); if (!nl) break; *nl = 0; char *colon = strchr(line, ':');
    if (colon) { *colon = 0; char *v = colon + 1; while (*v == ' ' || *v == '\t') ++v; if (!strcasecmp(line, "Content-Length")) clen = atol(v);
      else if (!strcasecmp(line, "Origin")) snprintf(r->origin, sizeof r->origin, "%s", v); else if (!strcasecmp(line, "Host")) snprintf(r->host, sizeof r->host, "%s", v);
      else if (!strcasecmp(line, "Transfer-Encoding")) { free(buf); return 411; }
      else if (tok && !strcasecmp(line, "Authorization")) r->auth = !strncasecmp(v, "Bearer ", 7) && !strcmp(v + 7, tok); } line = nl + 2; }
  if (clen > MAX_BODY) { free(buf); return 413; }
  if (clen > 0) { r->body = malloc((size_t)clen + 1); r->body_len = (size_t)clen; size_t have = n - hlen; if (have > (size_t)clen) have = (size_t)clen; memcpy(r->body, buf + hlen, have);
    while (have < (size_t)clen) { ssize_t k = recv(r->fd, r->body + have, (size_t)clen - have, 0); if (k <= 0 || LATE(60)) { free(buf); return -1; } have += (size_t)k; } r->body[clen] = 0; }
  free(buf); return 0;
}

// ---------------- sampler (llama.cpp order: penalties -> top_k -> top_p -> min_p -> temperature -> dist)
typedef struct { float temp, top_p, min_p, rep; int top_k, rep_n; uint64_t rng; } sparams;
typedef struct { int id; float l; } cand;
static int cmp_cand(const void *a, const void *b) { const float x = ((const cand *)a)->l, y = ((const cand *)b)->l; return x < y ? 1 : x > y ? -1 : 0; }
static double urand(uint64_t *s) { *s ^= *s >> 12; *s ^= *s << 25; *s ^= *s >> 27; return ((*s * 2685821657736338717ull) >> 11) * (1.0 / 9007199254740992.0); }
static int sample(const sparams *p, const int32_t *recent, int nrec, int ban) {
  const float *lg = lfm_logits(E); float *L = WORK; memcpy(L, lg, sizeof(float) * NVOC);
  if (ban >= 0) L[ban] = -INFINITY;
  if (p->rep != 1.0f) for (int i = 0; i < nrec; ++i) { const int t = recent[i]; int seen = 0; for (int j = 0; j < i; ++j) if (recent[j] == t) { seen = 1; break; } if (seen) continue; L[t] = L[t] <= 0 ? L[t] * p->rep : L[t] / p->rep; }
  if (p->temp <= 0) { int b = 0; for (int i = 1; i < NVOC; ++i) if (L[i] > L[b]) b = i; return b; }
  // candidates: logits within 20 of the max (min_p 0.05 keeps only those within 3; the tail below 20 is < e^-20 / temp), sorted; top_k cut
  static cand C[128000]; int n = 0; float mx = -INFINITY; for (int i = 0; i < NVOC; ++i) if (L[i] > mx) mx = L[i];
  for (int i = 0; i < NVOC; ++i) if (L[i] >= mx - 20.0f) { C[n].id = i; C[n].l = L[i]; ++n; }
  if (!n) return T_EOT;
  qsort(C, n, sizeof(cand), cmp_cand); if (p->top_k > 0 && n > p->top_k) n = p->top_k;
  if (p->top_p < 1.0f) { double s = 0, c = 0; for (int i = 0; i < n; ++i) s += exp(C[i].l - C[0].l); int keep = n; for (int i = 0; i < n; ++i) { c += exp(C[i].l - C[0].l) / s; if (c >= p->top_p) { keep = i + 1; break; } } n = keep; }
  if (p->min_p > 0) { const float lim = C[0].l + logf(p->min_p); int keep = 1; while (keep < n && C[keep].l >= lim) ++keep; n = keep; }
  double s = 0; for (int i = 0; i < n; ++i) s += exp((C[i].l - C[0].l) / p->temp); double u = urand((uint64_t *)&p->rng) * s, c = 0;
  for (int i = 0; i < n; ++i) { c += exp((C[i].l - C[0].l) / p->temp); if (c >= u) return C[i].id; }
  return C[n - 1].id;
}

// ---------------- generation output: reasoning / content / tool-call split, UTF-8 safe streaming, stop strings
typedef struct { char *s; size_t n, cap, sent; } buf;
static void badd(buf *b, const char *s, size_t n) { if (b->n + n + 1 > b->cap) { b->cap = (b->n + n + 1) * 2; b->s = realloc(b->s, b->cap); } memcpy(b->s + b->n, s, n); b->n += n; b->s[b->n] = 0; }
static size_t utf8_safe(const char *s, size_t n) {    // length of the longest prefix that does not end inside a UTF-8 sequence
  size_t i = n; int k = 0; while (i > 0 && k < 4 && ((unsigned char)s[i - 1] & 0xC0) == 0x80) { --i; ++k; }
  if (i == 0) return n; const unsigned char c = (unsigned char)s[i - 1]; const int need = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
  return (size_t)(k + 1) >= (size_t)need ? n : i - 1;
}
static char *utf8_dup(const char *s, size_t n) {   // copy with U+FFFD for every byte that is not valid UTF-8
  char *o = malloc(3 * n + 1); size_t k = 0;
  for (size_t i = 0; i < n;) { const unsigned char c = (unsigned char)s[i]; const size_t l = c < 0x80 ? 1 : c >= 0xC2 && c < 0xE0 ? 2 : (c >> 4) == 14 ? 3 : c >= 0xF0 && c < 0xF5 ? 4 : 0; int ok = l && i + l <= n;
    for (size_t j = 1; ok && j < l; ++j) ok = ((unsigned char)s[i + j] & 0xC0) == 0x80;
    if (ok && l > 2) { const unsigned char d = (unsigned char)s[i + 1]; ok = !(c == 0xE0 && d < 0xA0) && !(c == 0xED && d > 0x9F) && !(c == 0xF0 && d < 0x90) && !(c == 0xF4 && d > 0x8F); }
    if (ok && c) { memcpy(o + k, s + i, l); k += l; i += l; } else { if (c) { memcpy(o + k, "\xEF\xBF\xBD", 3); k += 3; } ++i; } }
  o[k] = 0; return o;
}
typedef struct {
  req *r; int stream; char id[48]; long created; int mode;   // mode: 0 content, 1 reasoning, 2 inside a tool call
  buf content, reasoning, tool; cJSON *tool_calls; int ntc; int finished; const char *finish;
  char **stops; int nstops; size_t stop_hold;
} gen;
static cJSON *chunk(gen *g, cJSON *delta, const char *finish) {
  cJSON *j = cJSON_CreateObject(); cJSON_AddStringToObject(j, "id", g->id); cJSON_AddStringToObject(j, "object", "chat.completion.chunk"); cJSON_AddNumberToObject(j, "created", (double)g->created);
  cJSON_AddStringToObject(j, "model", ALIAS); cJSON *ch = cJSON_AddArrayToObject(j, "choices"), *c = cJSON_CreateObject(); cJSON_AddNumberToObject(c, "index", 0);
  cJSON_AddItemToObject(c, "delta", delta); if (finish) cJSON_AddStringToObject(c, "finish_reason", finish); else cJSON_AddNullToObject(c, "finish_reason"); cJSON_AddItemToArray(ch, c); return j;
}
static void flush_field(gen *g, buf *b, const char *field, int final) {   // stream the unsent, complete part of content / reasoning
  if (!g->stream || g->r->failed) return; size_t end = b->n;
  if (!final && b == &g->content && g->stop_hold) end = end > g->stop_hold ? end - g->stop_hold : 0;
  if (end <= b->sent) return; end = b->sent + utf8_safe(b->s + b->sent, end - b->sent); if (end <= b->sent) return;
  char *t = utf8_dup(b->s + b->sent, end - b->sent); cJSON *d = cJSON_CreateObject(); cJSON_AddStringToObject(d, field, t); free(t);
  cJSON *j = chunk(g, d, NULL); sse(g->r, j); cJSON_Delete(j); b->sent = end;
}
static void on_token(gen *g, int id) {
  if (id == T_THINK) { g->mode = 1; return; }
  if (id == T_THINK_END) { if (g->mode == 1) { flush_field(g, &g->reasoning, "reasoning_content", 1); g->mode = 0; } return; }
  if (id == T_TC_START) { flush_field(g, &g->content, "content", 1); g->mode = 2; g->tool.n = 0; return; }
  if (id == T_TC_END) {
    if (g->mode == 2) { if (g->tool.s) g->tool.s[g->tool.n] = 0; char *ts = utf8_dup(g->tool.s ? g->tool.s : "", g->tool.s ? g->tool.n : 0); cJSON *tc = parse_tool_calls(ts, g->ntc); free(ts);
      if (tc) { for (cJSON *x = tc->child; x; x = x->next) ++g->ntc; if (!g->tool_calls) g->tool_calls = cJSON_CreateArray(); while (tc->child) cJSON_AddItemToArray(g->tool_calls, cJSON_DetachItemViaPointer(tc, tc->child)); }
      else { badd(&g->content, "<|tool_call_start|>", 19); if (g->tool.n) badd(&g->content, g->tool.s, g->tool.n); badd(&g->content, "<|tool_call_end|>", 17); }   // unparseable: keep as text
      cJSON_Delete(tc); g->mode = 0; }
    return; }
  if (tok_is_control(TK, id)) return;
  int n; const char *p = tok_piece(TK, id, &n);
  if (g->mode == 2) { badd(&g->tool, p, n); return; }
  if (g->mode == 1) { badd(&g->reasoning, p, n); flush_field(g, &g->reasoning, "reasoning_content", 0); return; }
  if (g->content.n == 0 && (g->reasoning.n > 0 || TMPL == 1)) { while (n > 0 && (*p == '\n' || *p == ' ')) { ++p; --n; } if (!n) return; }   // content after </think> (24B: always after a think block): leading whitespace dropped
  const size_t before = g->content.n; badd(&g->content, p, n); size_t cut = (size_t)-1;
  for (int i = 0; i < g->nstops; ++i) {
    const size_t sl = strlen(g->stops[i]); const size_t from = before >= sl ? before - sl + 1 : 0; char *m = memmem(g->content.s + from, g->content.n - from, g->stops[i], sl);
    if (m && (size_t)(m - g->content.s) < cut) cut = (size_t)(m - g->content.s);
  }
  if (cut != (size_t)-1) { g->content.n = cut; g->content.s[cut] = 0; g->finished = 1; g->finish = "stop"; }
  flush_field(g, &g->content, "content", 0);
}

// ---------------- /v1/chat/completions
static int gone(req *r) { char b; const ssize_t k = r->failed ? 0 : recv(r->fd, &b, 1, MSG_PEEK | MSG_DONTWAIT); if (!k || (k < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)) r->failed = 1; return r->failed; }   // closed by the client
static double now_ms(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
static double num_or(const cJSON *o, const char *k, double d) { const cJSON *v = cJSON_GetObjectItemCaseSensitive(o, k); return cJSON_IsNumber(v) ? v->valuedouble : d; }
static void handle_chat(req *r) {
  cJSON *body = r->body ? cJSON_Parse(r->body) : NULL; if (!body) { send_err(r, 400, "invalid JSON body"); return; }
  const cJSON *msgs = cJSON_GetObjectItemCaseSensitive(body, "messages"), *tools = cJSON_GetObjectItemCaseSensitive(body, "tools"), *kw = cJSON_GetObjectItemCaseSensitive(body, "chat_template_kwargs");
  chat_opts co = { 0, 0, 0, TMPL }; int budget = -1;
  if (cJSON_IsObject(kw)) { const cJSON *et = cJSON_GetObjectItemCaseSensitive(kw, "enable_thinking"); if (cJSON_IsBool(et)) co.thinking = cJSON_IsTrue(et);
    const cJSON *te = cJSON_GetObjectItemCaseSensitive(kw, "terse"); co.terse = cJSON_IsTrue(te); const cJSON *pt = cJSON_GetObjectItemCaseSensitive(kw, "preserve_thinking"); co.preserve_thinking = cJSON_IsTrue(pt); }
  const cJSON *eff = cJSON_GetObjectItemCaseSensitive(body, "reasoning_effort");
  if (cJSON_IsString(eff)) { const char *s = eff->valuestring;
    if (!strcmp(s, "none")) co.thinking = 0; else if (!strcmp(s, "minimal")) co.thinking = 1, budget = 64; else if (!strcmp(s, "low")) co.thinking = 1, budget = 256;
    else if (!strcmp(s, "medium")) co.thinking = 1, budget = 1024; else if (!strcmp(s, "high") || !strcmp(s, "xhigh") || !strcmp(s, "max")) co.thinking = 1, budget = -1; }
  { const cJSON *rb = cJSON_GetObjectItemCaseSensitive(body, "reasoning_budget_tokens"); if (cJSON_IsNumber(rb)) budget = rb->valueint; }
  char err[512]; char *prompt = chat_render(msgs, tools, &co, err, sizeof err); if (!prompt) { send_err(r, 400, "%s", err); cJSON_Delete(body); return; }
  const int CTX = lfm_ctx_max(E); if (strlen(prompt) / 32 > (size_t)CTX) { send_err(r, 400, "the prompt is far longer than this engine's context (%d tokens)", CTX); free(prompt); cJSON_Delete(body); return; }
  int32_t *ids = malloc(sizeof(int32_t) * (strlen(prompt) + 16));
  const int np = tok_encode(TK, prompt, strlen(prompt), 1, ids, (int)strlen(prompt) + 16); free(prompt);
  if (np <= 0 || np >= CTX) { send_err(r, 400, "the prompt is %d tokens; this engine's context is %d tokens", np, CTX); free(ids); cJSON_Delete(body); return; }
  sparams sp = { (float)num_or(body, "temperature", 0.2), (float)num_or(body, "top_p", 0.95), (float)num_or(body, "min_p", 0.05), (float)num_or(body, "repeat_penalty", 1.05), (int)num_or(body, "top_k", 80), 64, 0 };
  const double seed = num_or(body, "seed", -1); sp.rng = seed >= 0 ? (uint64_t)seed * 0x9E3779B97F4A7C15ull + 1 : (uint64_t)time(NULL) ^ ((uint64_t)getpid() << 32) ^ 0x5DEECE66Dull;
  int maxt = (int)num_or(body, "max_completion_tokens", num_or(body, "max_tokens", -1)); if (maxt < 0 || maxt > CTX - np) maxt = CTX - np;
  gen g = { 0 }; g.r = r; g.stream = cJSON_IsTrue(cJSON_GetObjectItemCaseSensitive(body, "stream")); g.created = (long)time(NULL); snprintf(g.id, sizeof g.id, "chatcmpl-%08x%08x", (unsigned)rand(), (unsigned)rand());
  g.mode = co.thinking == 1 ? 1 : 0;
  const cJSON *st = cJSON_GetObjectItemCaseSensitive(body, "stop");
  if (cJSON_IsString(st) && st->valuestring[0]) { g.stops = malloc(sizeof(char *)); g.stops[g.nstops++] = strdup(st->valuestring); }
  else if (cJSON_IsArray(st)) { g.stops = malloc(sizeof(char *) * (cJSON_GetArraySize(st) + 1)); for (const cJSON *x = st->child; x; x = x->next) if (cJSON_IsString(x) && x->valuestring[0]) g.stops[g.nstops++] = strdup(x->valuestring); }
  for (int i = 0; i < g.nstops; ++i) if (strlen(g.stops[i]) - 1 > g.stop_hold) g.stop_hold = strlen(g.stops[i]) - 1;
  // prompt: lfm_prompt reuses what it can of the engine state (canonical by default: the result depends only on this request)
  const double t0 = now_ms(); lfm_prompt_info pi;
  if (lfm_prompt(E, ids, np, REUSE, &pi)) { lfm_reset(E); send_err(r, 500, "NPU evaluation failed (state reset)"); free(ids); cJSON_Delete(body); return; }
  const int lcp = pi.keep;
  const double t1 = now_ms();
  fprintf(stderr, "[serve] prompt %d tokens: common prefix %d, reused %d, re-evaluated %d, evaluated %d in %.1f ms; thinking %d budget %d temp %.2f max %d%s\n", np, pi.lcp, lcp, pi.reeval, pi.evaluated, t1 - t0, co.thinking, budget, sp.temp, maxt, g.stream ? " stream" : "");
  if (g.stream) { send_head(r, 200, "text/event-stream", -1, "Cache-Control: no-cache\r\n"); cJSON *d = cJSON_CreateObject(); cJSON_AddStringToObject(d, "role", "assistant"); cJSON_AddNullToObject(d, "content"); cJSON *j = chunk(&g, d, NULL); sse(r, j); cJSON_Delete(j); }
  // generation
  int32_t *seq = malloc(sizeof(int32_t) * (np + maxt + 1)); memcpy(seq, ids, sizeof(int32_t) * np); int ns = np, ngen = 0, nthink = 0;
  while (!g.finished && !gone(r) && !g_stop) {
    if (ngen >= maxt) { g.finished = 1; g.finish = "length"; break; }
    int tok; const int nrec = ns < sp.rep_n ? ns : sp.rep_n;
    if (g.mode == 1 && budget >= 0 && nthink >= budget) tok = T_THINK_END;                      // reasoning budget reached: close the block
    else tok = sample(&sp, seq + ns - nrec, nrec, co.thinking == 1 ? -1 : T_THINK);
    if (tok == T_EOT || tok == T_IM_END) { g.finished = 1; g.finish = "stop"; break; }
    if (g.mode == 1) ++nthink;
    seq[ns++] = tok; ++ngen; on_token(&g, tok);
    if (g.finished || gone(r) || g_stop) break;
    if (ngen >= maxt) { g.finished = 1; g.finish = "length"; break; }
    if (lfm_eval(E, &tok, 1)) { lfm_reset(E); g.finish = "error"; break; }
  }
  const double t2 = now_ms(); if (g.ntc && (!g.finish || !strcmp(g.finish, "stop"))) g.finish = "tool_calls";
  if (g.mode == 2 && g.tool.n) { badd(&g.content, "<|tool_call_start|>", 19); badd(&g.content, g.tool.s, g.tool.n); }   // unterminated call: keep its text
  fprintf(stderr, "[serve] generated %d tokens in %.1f ms (%.1f tok/s), finish %s%s\n", ngen, t2 - t1, ngen ? ngen * 1000.0 / (t2 - t1) : 0, g.finish ? g.finish : "?", r->failed ? " (client gone)" : "");
  cJSON *timings = cJSON_CreateObject(); cJSON_AddNumberToObject(timings, "cache_n", lcp); cJSON_AddNumberToObject(timings, "prompt_n", np - lcp); cJSON_AddNumberToObject(timings, "prompt_ms", t1 - t0);
  cJSON_AddNumberToObject(timings, "prompt_per_second", (np - lcp) * 1000.0 / (t1 - t0 + 1e-9)); cJSON_AddNumberToObject(timings, "predicted_n", ngen); cJSON_AddNumberToObject(timings, "predicted_ms", t2 - t1);
  cJSON_AddNumberToObject(timings, "predicted_per_second", ngen * 1000.0 / (t2 - t1 + 1e-9));
  cJSON *usage = cJSON_CreateObject(); cJSON_AddNumberToObject(usage, "prompt_tokens", np); cJSON_AddNumberToObject(usage, "completion_tokens", ngen); cJSON_AddNumberToObject(usage, "total_tokens", np + ngen);
  if (g.stream) {
    flush_field(&g, &g.reasoning, "reasoning_content", 1); flush_field(&g, &g.content, "content", 1);
    if (g.tool_calls) { cJSON *d = cJSON_CreateObject(); cJSON_AddItemToObject(d, "tool_calls", cJSON_Duplicate(g.tool_calls, 1)); cJSON *j = chunk(&g, d, NULL); sse(r, j); cJSON_Delete(j); }
    cJSON *j = chunk(&g, cJSON_CreateObject(), g.finish ? g.finish : "stop"); cJSON_AddItemToObject(j, "usage", usage); cJSON_AddItemToObject(j, "timings", timings); sse(r, j); cJSON_Delete(j);
    send_all(r, "data: [DONE]\n\n", 14);
  } else {
    cJSON *j = cJSON_CreateObject(); cJSON_AddStringToObject(j, "id", g.id); cJSON_AddStringToObject(j, "object", "chat.completion"); cJSON_AddNumberToObject(j, "created", (double)g.created); cJSON_AddStringToObject(j, "model", ALIAS);
    cJSON *ch = cJSON_AddArrayToObject(j, "choices"), *c = cJSON_CreateObject(), *m = cJSON_CreateObject(); cJSON_AddNumberToObject(c, "index", 0); cJSON_AddStringToObject(m, "role", "assistant");
    if (g.content.n || !g.tool_calls) { char *u = utf8_dup(g.content.s ? g.content.s : "", g.content.n); cJSON_AddStringToObject(m, "content", u); free(u); } else cJSON_AddNullToObject(m, "content");
    if (g.reasoning.n) { char *u = utf8_dup(g.reasoning.s, g.reasoning.n); cJSON_AddStringToObject(m, "reasoning_content", u); free(u); }
    if (g.tool_calls) { for (cJSON *x = g.tool_calls->child; x; x = x->next) cJSON_DeleteItemFromObject(x, "index"); cJSON_AddItemToObject(m, "tool_calls", g.tool_calls); g.tool_calls = NULL; }
    cJSON_AddItemToObject(c, "message", m); cJSON_AddStringToObject(c, "finish_reason", g.finish ? g.finish : "stop"); cJSON_AddItemToArray(ch, c);
    cJSON_AddItemToObject(j, "usage", usage); cJSON_AddItemToObject(j, "timings", timings); send_json(r, 200, j); cJSON_Delete(j);
  }
  for (int i = 0; i < g.nstops; ++i) free(g.stops[i]); free(g.stops); free(g.content.s); free(g.reasoning.s); free(g.tool.s); cJSON_Delete(g.tool_calls); free(seq); free(ids); cJSON_Delete(body);
}

static void handle(req *r) {
  char *q = strchr(r->path, '?'); if (q) *q = 0;
  if (!origin_ok(r->origin) || !host_ok(r->host)) { r->origin[0] = 0; send_err(r, 403, "this web page may not use the server (see LFM_CORS, LFM_HOSTS)"); return; }
  if (!strcmp(r->method, "GET") && (!strcmp(r->path, "/") || !strcmp(r->path, "/index.html"))) {   // no token needed: the page holds nothing private, its requests do need it
    const long n = (long)(webui_end - webui); send_head(r, 200, "text/html; charset=utf-8", n, "Cache-Control: no-cache\r\nX-Frame-Options: DENY\r\nX-Content-Type-Options: nosniff\r\nReferrer-Policy: no-referrer\r\n"
      "Content-Security-Policy: default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; img-src data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'\r\n"); send_all(r, webui, (size_t)n); return; }
  if (!strcmp(r->method, "GET") && !strcmp(r->path, "/favicon.ico")) { send_head(r, 204, NULL, 0, NULL); return; }
  if (!r->auth && strcmp(r->method, "OPTIONS") && strcmp(r->path, "/health")) { send_err(r, 401, "token needed (Authorization: Bearer)"); return; }
  if (!strcmp(r->method, "OPTIONS")) { send_head(r, 204, NULL, 0, "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\n"); return; }
  if (!strcmp(r->method, "GET") && (!strcmp(r->path, "/health") || !strcmp(r->path, "/v1/health"))) { cJSON *j = cJSON_CreateObject(); cJSON_AddStringToObject(j, "status", "ok"); send_json(r, 200, j); cJSON_Delete(j); return; }
  if (!strcmp(r->method, "GET") && (!strcmp(r->path, "/v1/models") || !strcmp(r->path, "/models"))) {
    cJSON *j = cJSON_CreateObject(), *a; cJSON_AddStringToObject(j, "object", "list"); a = cJSON_AddArrayToObject(j, "data"); cJSON *m = cJSON_CreateObject();
    cJSON_AddStringToObject(m, "id", ALIAS); cJSON_AddStringToObject(m, "object", "model"); cJSON_AddNumberToObject(m, "created", 0); cJSON_AddStringToObject(m, "owned_by", "local");
    cJSON *meta = cJSON_AddObjectToObject(m, "meta"); cJSON_AddNumberToObject(meta, "n_ctx_train", 128000); cJSON_AddNumberToObject(meta, "n_ctx", lfm_ctx_max(E)); cJSON_AddNumberToObject(meta, "n_vocab", NVOC);
    cJSON_AddItemToArray(a, m); send_json(r, 200, j); cJSON_Delete(j); return; }
  if (!strcmp(r->method, "POST") && (!strcmp(r->path, "/v1/chat/completions") || !strcmp(r->path, "/chat/completions"))) { handle_chat(r); return; }
  send_err(r, 404, "no route for %s %s", r->method, r->path);
}
static void on_stop(int s) { (void)s; if (g_stop) _exit(1); g_stop = 1; }   // a second signal exits at once
int main(int argc, char **argv) {
  const char *host = "127.0.0.1", *R = getenv("LFM_ONECALL_DIR") && *getenv("LFM_ONECALL_DIR") ? getenv("LFM_ONECALL_DIR") : ".";   /* program/asset root (default: cwd) */ int port = 8102, CTXW = 0, PFCH = 1; char pr[600], pf[600], as[600], tk[700], lp[600], lpf[600];
  snprintf(pr, sizeof pr, "%s/progsV", R); snprintf(pf, sizeof pf, "%s/pf", R); snprintf(as, sizeof as, "%s/assets", R); snprintf(lp, sizeof lp, "%s/progsL", R); snprintf(lpf, sizeof lpf, "%s/pfL", R);   /* --ctx > 4096: segmented attention programs */
  for (int i = 1; i < argc; ++i) {
    if (!strcmp(argv[i], "--host") && i + 1 < argc) host = argv[++i]; else if (!strcmp(argv[i], "--port") && i + 1 < argc) port = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--progs") && i + 1 < argc) snprintf(pr, sizeof pr, "%s", argv[++i]); else if (!strcmp(argv[i], "--pf") && i + 1 < argc) snprintf(pf, sizeof pf, "%s", argv[++i]);
    else if (!strcmp(argv[i], "--assets") && i + 1 < argc) snprintf(as, sizeof as, "%s", argv[++i]); else if (!strcmp(argv[i], "--alias") && i + 1 < argc) ALIAS = argv[++i];
    else if (!strcmp(argv[i], "--template") && i + 1 < argc) { ++i; if (!strcmp(argv[i], "24b")) TMPL = 1; else if (!strcmp(argv[i], "8b")) TMPL = 0; else { fprintf(stderr, "--template 8b|24b\n"); return 1; } }
    else if (!strcmp(argv[i], "--reuse") && i + 1 < argc) { ++i; REUSE = !strcmp(argv[i], "max") ? 1 : 0; }
    else if (!strcmp(argv[i], "--ctx") && i + 1 < argc) CTXW = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--pf-fused")) PFCH = 0;   /* fused prefill attention programs (+~1.1 GB dma-buf) instead of the chain */
    else if (!strcmp(argv[i], "--long-progs") && i + 1 < argc) snprintf(lp, sizeof lp, "%s", argv[++i]); else if (!strcmp(argv[i], "--long-pf") && i + 1 < argc) snprintf(lpf, sizeof lpf, "%s", argv[++i]);
    else { fprintf(stderr, "usage: lfm_serve [--host H] [--port P] [--progs DIR] [--pf DIR|none] [--assets DIR] [--alias NAME] [--template 8b|24b] [--reuse canonical|max] [--ctx N --long-progs DIR --long-pf DIR] [--pf-fused]\n"); return 1; }
  }
  struct sockaddr_in a = { 0 }; a.sin_family = AF_INET; a.sin_port = htons((uint16_t)port); if (!strcmp(host, "localhost")) host = "127.0.0.1";
  if (inet_pton(AF_INET, host, &a.sin_addr) != 1) { fprintf(stderr, "--host %s: not an IPv4 address\n", host); return 1; }   // unchecked, it meant 0.0.0.0: every network
  snprintf(tk, sizeof tk, "%s/tok.bin", as); TK = tok_load(tk); if (!TK) { fprintf(stderr, "tokenizer %s\n", tk); return 2; }
  lfm_opts o = { pr, strcmp(pf, "none") ? pf : NULL, as, NULL, 8, 8, CTXW, lp, lpf, PFCH }; E = lfm_open(&o); if (!E) return 2; NVOC = lfm_n_vocab(E);
  if (tok_n_vocab(TK) > NVOC) { fprintf(stderr, "%s: %d tokens, the model has %d\n", tk, tok_n_vocab(TK), NVOC); return 2; }   // token ids index the logits
  WORK = malloc(sizeof(float) * NVOC);
  int s = socket(AF_INET, SOCK_STREAM, 0), one = 1; setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
  if (bind(s, (struct sockaddr *)&a, sizeof a) || listen(s, 16)) { perror("bind/listen"); return 3; }
  // sigaction WITHOUT SA_RESTART: bionic's signal() restarts accept(), so SIGTERM only set the flag and the server never exited
  // (2026-12-12: pkill and timeout 900 both left a root lfm_serve holding the NPU buffers for 5.7 h)
  struct sigaction sa = { 0 }; sa.sa_handler = on_stop; sigemptyset(&sa.sa_mask); sa.sa_flags = 0; sigaction(SIGINT, &sa, NULL); sigaction(SIGTERM, &sa, NULL);
  signal(SIGPIPE, SIG_IGN); srand((unsigned)time(NULL));
  fprintf(stderr, "[serve] listening on http://%s:%d (model %s, context %d)\n", host, port, ALIAS, lfm_ctx_max(E));
  const int idle = getenv("LFM_IDLE_MS") ? atoi(getenv("LFM_IDLE_MS")) : 3000; int awake = 1;
  // Browsers open spare connections and leave them silent: those wait in w[] (2 s at most) while the ones that have something to say are served.
  const int quit = getenv("LFM_QUIT_MS") ? atoi(getenv("LFM_QUIT_MS")) : 0; double heard = now_ms();   // > 0: stop by itself after this long without any request (an open page asks every 15 s)
  enum { NW = 64 }; struct { int fd; double t; } w[NW]; int nw = 0; double last = now_ms();
  while (!g_stop) {
    struct pollfd pf[NW + 1]; pf[0] = (struct pollfd){ s, nw < NW ? POLLIN : 0, 0 }; for (int i = 0; i < nw; ++i) pf[i + 1] = (struct pollfd){ w[i].fd, POLLIN, 0 };
    const int n0 = nw, k = poll(pf, (nfds_t)nw + 1, nw ? 200 : awake ? idle : quit > 0 ? 1000 : -1); if (k < 0) { if (errno != EINTR) { perror("poll"); usleep(100000); } continue; }
    if (quit > 0 && !nw && !pf[0].revents && now_ms() - heard > quit) { fprintf(stderr, "[serve] no request for %d s\n", quit / 1000); break; }
    if (awake && now_ms() - last >= idle) { lfm_wake(E, 0); awake = 0; }   // idle: let the NPU and the memory clock rest
    if (pf[0].revents) {
      const int c = accept(s, NULL, NULL); if (c < 0) { if (errno != EINTR) { perror("accept"); if (errno == EBADF || errno == EINVAL || errno == ENOTSOCK) break; usleep(100000); } }
      else { struct timeval rt = { 2, 0 }, wt = { 30, 0 }; setsockopt(c, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one); setsockopt(c, SOL_SOCKET, SO_RCVTIMEO, &rt, sizeof rt); setsockopt(c, SOL_SOCKET, SO_SNDTIMEO, &wt, sizeof wt);
        w[nw].fd = c; w[nw++].t = now_ms(); }
    }
    for (int i = 0; i < n0 && !g_stop; ++i) if (pf[i + 1].revents) {
      req r = { 0 }; r.fd = w[i].fd; w[i].fd = -1; const int rc = read_request(&r); if (rc >= 0) heard = now_ms();
      if (rc > 0) send_err(&r, rc, "bad request"); else if (rc == 0) { if (!strcmp(r.method, "POST")) { if (!awake) { lfm_wake(E, 1); awake = 1; } } handle(&r); if (!strcmp(r.method, "POST")) last = heard = now_ms(); }
      free(r.body); close(r.fd);
      if (rc == 0 && !strcmp(r.method, "POST")) for (int q = 0; q < nw; ++q) w[q].t = now_ms();   // the others could not be heard during a long answer
    }
    int m = 0; for (int i = 0; i < nw; ++i) { if (w[i].fd < 0) continue; if (now_ms() - w[i].t > 2000) { struct pollfd q = { w[i].fd, POLLIN, 0 }; if (poll(&q, 1, 0) <= 0) { close(w[i].fd); continue; } } w[m++] = w[i]; } nw = m;
  }
  for (int i = 0; i < nw; ++i) close(w[i].fd);
  fprintf(stderr, "[serve] stopped\n"); return 0;
}
