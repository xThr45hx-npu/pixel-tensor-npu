// bonsai_serve.inc — OpenAI-style HTTP server inside bonsai_npu (--serve PORT): / (chat page), /health, /v1/models, /v1/chat/completions (stream or not,
// thinking, tool calls, pictures as data: URLs). One request at a time. The conversation stays in the model: a request whose text continues the last one reads only
// the new part. If the last reply comes back changed, or is asked for again, it restarts from the checkpoint before that
// reply; a new conversation with the same system prompt and tools restarts from the checkpoint after them; otherwise from position 0.
// Chat format = the GGUF's template with preserve_thinking (every assistant turn keeps its <think> block, as it is in the model state).
#include <arpa/inet.h>
#include <poll.h>
#include <errno.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <stdarg.h>
#include <strings.h>
#include <sys/socket.h>
#include "cJSON.h"
#define ALIAS "bonsai-27b"
// The chat page (webui.html), served at /. One file, uses only this server, keeps its chats in the browser. Same page as models/lfm2_onecall, plus photos.
#ifndef WEBUI
#define WEBUI "webui.html"
#endif
__asm__(".section .rodata\n.balign 16\nwebui:\n.incbin \"" WEBUI "\"\nwebui_end:\n.byte 0\n.previous\n"); extern const char webui[], webui_end[];
static volatile sig_atomic_t g_quit;
typedef struct { char *s; size_t n, cap; } Str;
static void sadd(Str *b, const char *s, size_t n) { if (b->n + n + 1 > b->cap) { b->cap = (b->n + n + 1) * 2; b->s = realloc(b->s, b->cap); } memcpy(b->s + b->n, s, n); b->n += n; b->s[b->n] = 0; }
static void sputs(Str *b, const char *s) { sadd(b, s, strlen(s)); }
static void strimadd(Str *b, const char *s) { size_t n = strlen(s); while (n && strchr(" \t\r\n", *s)) { ++s; --n; } while (n && strchr(" \t\r\n", s[n - 1])) --n; sadd(b, s, n); }

// ---- state checkpoint: DeltaNet + conv state at one position (KV rows before it never change)
typedef struct { uint8_t *mem; int pos; size_t text; float *lg; } Ckpt;   // text = length of the conversation text at pos; lg = the scores there
static void ck_copy(Ckpt *c, int save) {
  size_t o = 0; q_drain();
  if (!c->mem) { size_t n = 0; for (int il = 0; il < NL; ++il) if (!is_attn(il)) n += g_dnS[il][0].n + g_dnC[il][0].n; c->mem = malloc(n); }
  for (int il = 0; il < NL; ++il) if (!is_attn(il)) for (int k = 0; k < 2; ++k) {
    Buf *b = k ? &g_dnC[il][g_dncur[il]] : &g_dnS[il][g_dncur[il]];
    if (save) { OK(Buffer_InvalidateCache(b->buf), "ckpt inval"); memcpy(c->mem + o, b->host, b->n); } else { memcpy(b->host, c->mem + o, b->n); OK(Buffer_FlushCache(b->buf), "ckpt flush"); }
    o += b->n;
  }
}

// ---- HTTP (from lfm_serve.c)
typedef struct { int fd, failed; char method[8], path[1024]; char *body; int deny, auth; } Req;
static int send_all(Req *r, const void *buf, size_t n) {
  if (r->failed) return -1; const char *p = buf;
  while (n) { ssize_t w = send(r->fd, p, n, MSG_NOSIGNAL); if (w < 0) { if (errno == EINTR && !g_quit) continue; r->failed = 1; return -1; } p += w; n -= (size_t)w; }
  return 0;
}
static void sendf(Req *r, const char *fmt, ...) { char *s = NULL; va_list ap; va_start(ap, fmt); int n = vasprintf(&s, fmt, ap); va_end(ap); if (n < 0) return; send_all(r, s, (size_t)n); free(s); }
static const char *status_text(int s) { switch (s) { case 200: return "OK"; case 204: return "No Content"; case 400: return "Bad Request"; case 401: return "Unauthorized"; case 403: return "Forbidden"; case 404: return "Not Found"; case 411: return "Length Required"; case 503: return "Service Unavailable"; default: return s < 500 ? "Bad Request" : "Internal Server Error"; } }
static void send_head(Req *r, int status, const char *ctype, long len, const char *extra) {
  sendf(r, "HTTP/1.1 %d %s\r\nConnection: close\r\n", status, status_text(status)); if (extra) send_all(r, extra, strlen(extra));
  if (ctype) sendf(r, "Content-Type: %s\r\n", ctype); if (len >= 0) sendf(r, "Content-Length: %ld\r\n", len); sendf(r, "\r\n");
}
static void send_json(Req *r, int status, cJSON *j) { char *s = cJSON_PrintUnformatted(j); send_head(r, status, "application/json; charset=utf-8", (long)strlen(s), NULL); send_all(r, s, strlen(s)); free(s); cJSON_Delete(j); }
static void send_err(Req *r, int status, const char *msg) {
  fprintf(stderr, "[serve] %d %s: %s\n", status, r->path, msg); cJSON *j = cJSON_CreateObject(), *e = cJSON_AddObjectToObject(j, "error");
  cJSON_AddNumberToObject(e, "code", status); cJSON_AddStringToObject(e, "message", msg); send_json(r, status, j);
}
// who may use the server: programs (no Origin header), pages served from this phone, sites named in BN_CORS; Host = an address or localhost (BN_HOSTS adds names): a DNS name there = a web page that pointed its own name here
static int in_list(const char *l, const char *s, size_t n) { for (; l && *l;) { while (*l == ',' || *l == ' ') ++l; const size_t k = strcspn(l, ", "); if (k && k == n && !strncasecmp(l, s, n)) return 1; l += k; } return 0; }
static int name_local(const char *h, size_t n) { return (n == 9 && (!strncasecmp(h, "localhost", 9) || !strncmp(h, "127.0.0.1", 9))) || (n == 5 && !strncmp(h, "[::1]", 5)); }
static size_t name_len(const char *h) { return *h == '[' ? strcspn(h, "]\r ") + 1 : strcspn(h, ":/\r "); }
static int origin_ok(const char *o) { while (*o == ' ') ++o; if (in_list(getenv("BN_CORS"), o, strcspn(o, "\r "))) return 1; const char *h = !strncasecmp(o, "http://", 7) ? o + 7 : !strncasecmp(o, "https://", 8) ? o + 8 : NULL; return h && name_local(h, name_len(h)); }
static int host_ok(const char *h) { while (*h == ' ') ++h; const size_t n = name_len(h); char t[64]; struct in_addr a; if (!n || *h == '[' || name_local(h, n) || in_list(getenv("BN_HOSTS"), h, n)) return 1; if (n >= sizeof t) return 0; memcpy(t, h, n); t[n] = 0; return inet_pton(AF_INET, t, &a) == 1; }
static int read_request(Req *r) {
  enum { HDR = 64 * 1024, BODY = 32 * 1024 * 1024 }; char *buf = malloc(HDR + 1), *end = NULL; size_t n = 0;
  const double t0 = now_ms();
  while (!end) { if (n >= HDR) { free(buf); return 400; } ssize_t k = recv(r->fd, buf + n, HDR - n, 0); if (k <= 0 || now_ms() - t0 > 10e3) { free(buf); return -1; } n += (size_t)k; buf[n] = 0; end = strstr(buf, "\r\n\r\n"); }
  const size_t hl = (size_t)(end - buf) + 4; long cl = -1; static const char *tok; static int ti; if (!ti) { ti = 1; tok = getenv("BN_TOKEN"); if (tok && !*tok) tok = NULL; } int auth = !tok; if (sscanf(buf, "%7s %1023s", r->method, r->path) < 2) { free(buf); return 400; }
  for (char *l = strstr(buf, "\r\n") + 2; l < end;) { char *nl = strstr(l, "\r\n"); if (!nl) break; if (!strncasecmp(l, "Content-Length:", 15)) cl = atol(l + 15);
    else if (!strncasecmp(l, "Origin:", 7)) r->deny |= !origin_ok(l + 7);   // a page of some other site
    else if (!strncasecmp(l, "Transfer-Encoding:", 18)) { free(buf); return 411; }
    else if (!strncasecmp(l, "Host:", 5)) r->deny |= !host_ok(l + 5);
    else if (tok && !strncasecmp(l, "Authorization:", 14)) { char *h = l + 14; while (*h == ' ') ++h; const size_t k = strlen(tok); if (!strncasecmp(h, "Bearer ", 7) && (size_t)(nl - h - 7) == k && !memcmp(h + 7, tok, k)) auth = 1; }
    l = nl + 2; }
  r->auth = auth;
  if (cl > BODY) { free(buf); return 400; }
  if (cl > 0) { r->body = malloc((size_t)cl + 1); size_t h = n - hl; if (h > (size_t)cl) h = (size_t)cl; memcpy(r->body, buf + hl, h);
    while (h < (size_t)cl) { ssize_t k = recv(r->fd, r->body + h, (size_t)cl - h, 0); if (k <= 0 || now_ms() - t0 > 60e3) { free(buf); return -1; } h += (size_t)k; } r->body[cl] = 0; }
  free(buf); return 0;
}

// ---- chat template
static const char *TOOLS_HEAD = "# Tools\n\nYou have access to the following functions:\n\n<tools>";
static const char *TOOLS_TAIL = "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>";
static const cJSON *jget(const cJSON *o, const char *k) { return cJSON_GetObjectItemCaseSensitive(o, k); }
#include "vision.inc"
static char *content_text(const cJSON *c, PicL *pl, const char **err) {                      // string, or an array of {type: text} and, with pl, {type: image_url}; NULL = unsupported part
  Str t = { 0 }; sadd(&t, "", 0); if (cJSON_IsString(c)) sputs(&t, c->valuestring);
  else if (cJSON_IsArray(c)) for (const cJSON *x = c->child; x; x = x->next) { const cJSON *s = jget(x, "text");
    if (pl && jget(x, "image_url")) { if ((*err = pic_part(x, pl))) { free(t.s); return NULL; } sputs(&t, PIC_IN); pl->v[pl->n - 1].p.off = t.n; sputs(&t, PIC_PAD PIC_OUT); continue; }
    if (!cJSON_IsString(s)) { free(t.s); return NULL; } sputs(&t, s->valuestring); }
  return t.s;
}
static void defuse(Str *o, size_t from) {                        // "<|im_end|>" written inside a message must stay text, not end the turn: [|im_end|] (same length)
  static const char *const M[] = { "<|im_start|>", "<|im_end|>", "<|endoftext|>" };
  for (int k = 0; o->s && from < o->n && k < 3; ++k) for (char *p = o->s + from; (p = strstr(p, M[k])); ) { *p = '['; p += strlen(M[k]); p[-1] = ']'; }
}
static void strimsafe(Str *o, const char *c, PicL *pl, int k0) { const size_t n = o->n, lead = strspn(c, " \t\r\n"); strimadd(o, c); defuse(o, n); for (int k = k0; k < pl->n; ++k) pl->v[k].p.off += n - lead; }   // pictures from k0 on: place in this message -> place in the whole text
static const char *render(const cJSON *msgs, const cJSON *tools, int think, Str *o, PicL *pl) {   // NULL = ok, else the error
  const cJSON *m0 = cJSON_IsArray(msgs) ? msgs->child : NULL; if (!m0) return "no messages";
  const char *r0 = cJSON_GetStringValue(jget(m0, "role")); const int sys = r0 && (!strcmp(r0, "system") || !strcmp(r0, "developer")), tl = cJSON_IsArray(tools) && tools->child;
  char *s0 = sys ? content_text(jget(m0, "content"), NULL, NULL) : NULL; if (sys && !s0) return "unsupported content in the system message";
  if (tl || sys) {
    sputs(o, "<|im_start|>system\n");
    if (tl) { sputs(o, TOOLS_HEAD); for (const cJSON *t = tools->child; t; t = t->next) { char *j = cJSON_PrintUnformatted(t); sputs(o, "\n"); sputs(o, j); free(j); } sputs(o, TOOLS_TAIL); if (sys && *s0) sputs(o, "\n\n"); }
    if (sys) strimadd(o, s0); sputs(o, "<|im_end|>\n");
  }
  free(s0); int user = 0;
  for (const cJSON *m = sys ? m0->next : m0; m; m = m->next) {
    const char *role = cJSON_GetStringValue(jget(m, "role")); const int k0 = pl->n; const char *pe = NULL; char *c = content_text(jget(m, "content"), role && (!strcmp(role, "user") || !strcmp(role, "tool")) ? pl : NULL, &pe); if (pe) return pe; if (!role || !c) { free(c); return "each message needs a role and text content"; }
    if (!strcmp(role, "user")) { user = 1; sputs(o, "<|im_start|>user\n"); strimsafe(o, c, pl, k0); sputs(o, "<|im_end|>\n"); }
    else if (!strcmp(role, "assistant")) {
      const char *rs = cJSON_GetStringValue(jget(m, "reasoning_content")); char *te = strstr(c, "</think>"); const char *body = c; char *rc = NULL;
      if (!rs && te) { *te = 0; char *ts = strstr(c, "<think>"); rc = ts ? ts + 7 : c; rs = rc; body = te + 8; }
      sputs(o, "<|im_start|>assistant\n<think>\n"); if (rs) strimadd(o, rs); sputs(o, "\n</think>\n\n"); const size_t b0 = o->n; strimadd(o, body);
      const cJSON *tcs = jget(m, "tool_calls"); int first = 1;
      if (cJSON_IsArray(tcs)) for (const cJSON *t = tcs->child; t; t = t->next) {
        const cJSON *f = jget(t, "function"); if (!f) f = t; const char *nm = cJSON_GetStringValue(jget(f, "name")); const cJSON *ar = jget(f, "arguments"); cJSON *pa = cJSON_IsString(ar) ? cJSON_Parse(ar->valuestring) : NULL;
        sputs(o, first ? (o->n > b0 ? "\n\n" : "") : "\n"); first = 0; sputs(o, "<tool_call>\n<function="); sputs(o, nm ? nm : ""); sputs(o, ">\n");
        const cJSON *A = pa ? pa : ar; if (cJSON_IsObject(A)) for (const cJSON *x = A->child; x; x = x->next) {
          sputs(o, "<parameter="); sputs(o, x->string); sputs(o, ">\n"); if (cJSON_IsString(x)) sputs(o, x->valuestring); else { char *j = cJSON_PrintUnformatted(x); sputs(o, j); free(j); } sputs(o, "\n</parameter>\n"); }
        sputs(o, "</function>\n</tool_call>"); cJSON_Delete(pa);
      }
      sputs(o, "<|im_end|>\n");
    } else if (!strcmp(role, "tool")) {
      const char *pr = m->prev && m != msgs->child ? cJSON_GetStringValue(jget(m->prev, "role")) : NULL, *nr = m->next ? cJSON_GetStringValue(jget(m->next, "role")) : NULL;
      if (!pr || strcmp(pr, "tool")) sputs(o, "<|im_start|>user"); sputs(o, "\n<tool_response>\n"); strimsafe(o, c, pl, k0); sputs(o, "\n</tool_response>"); if (!nr || strcmp(nr, "tool")) sputs(o, "<|im_end|>\n");
    } else { free(c); return "unknown message role"; }
    free(c);
  }
  if (!user) return "no user message";
  sputs(o, "<|im_start|>assistant\n"); sputs(o, think ? "<think>\n" : "<think>\n\n</think>\n\n"); return NULL;
}

// ---- one reply
typedef struct { Req *r; int stream, mode, ntc, hold; char id[40]; long created; Str text, content, reasoning, tool; size_t csent, rsent; int fresh; cJSON *calls; const cJSON *tools; const char *stops[8]; int nstops, stopped; } Gen;   // mode 0 content, 1 reasoning, 2 tool call
static cJSON *chunk(Gen *g, cJSON *delta, const char *finish) {
  cJSON *j = cJSON_CreateObject(), *c = cJSON_CreateObject(); cJSON_AddStringToObject(j, "id", g->id); cJSON_AddStringToObject(j, "object", "chat.completion.chunk"); cJSON_AddNumberToObject(j, "created", (double)g->created); cJSON_AddStringToObject(j, "model", ALIAS);
  cJSON_AddNumberToObject(c, "index", 0); cJSON_AddItemToObject(c, "delta", delta); if (finish) cJSON_AddStringToObject(c, "finish_reason", finish); else cJSON_AddNullToObject(c, "finish_reason"); cJSON_AddItemToArray(cJSON_AddArrayToObject(j, "choices"), c); return j;
}
static void sse(Req *r, cJSON *j) { char *s = cJSON_PrintUnformatted(j); sendf(r, "data: %s\n\n", s); free(s); cJSON_Delete(j); }
static size_t utf8_safe(const char *s, size_t n) {
  size_t i = n; int k = 0; while (i > 0 && k < 4 && ((unsigned char)s[i - 1] & 0xC0) == 0x80) { --i; ++k; }
  if (!i) return n; const unsigned char c = (unsigned char)s[i - 1]; const int need = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1; return k + 1 >= need ? n : i - 1;
}
static char *utf8_dup(const char *s, size_t n) {                 // copy with U+FFFD for every byte that is not valid UTF-8
  char *o = malloc(3 * n + 1); size_t k = 0;
  for (size_t i = 0; i < n;) { const unsigned char c = (unsigned char)s[i]; const size_t l = c < 0x80 ? 1 : c >= 0xC2 && c < 0xE0 ? 2 : (c >> 4) == 14 ? 3 : c >= 0xF0 && c < 0xF5 ? 4 : 0; int ok = l && i + l <= n;
    for (size_t j = 1; ok && j < l; ++j) ok = ((unsigned char)s[i + j] & 0xC0) == 0x80;
    if (ok && l > 2) { const unsigned char d = (unsigned char)s[i + 1]; ok = !(c == 0xE0 && d < 0xA0) && !(c == 0xED && d > 0x9F) && !(c == 0xF0 && d < 0x90) && !(c == 0xF4 && d > 0x8F); }
    if (ok && c) { memcpy(o + k, s + i, l); k += l; i += l; } else { if (c) { memcpy(o + k, "\xEF\xBF\xBD", 3); k += 3; } ++i; } }
  o[k] = 0; return o;
}
static void flush_to(Gen *g, Str *b, size_t *sent, const char *field, int final) {
  if (!g->stream) return; size_t e = b->n; if (!final && b == &g->content) e = e > (size_t)g->hold ? e - g->hold : 0; if (e <= *sent) return;
  if (!final) e = *sent + utf8_safe(b->s + *sent, e - *sent); if (e <= *sent) return;
  char *t = utf8_dup(b->s + *sent, e - *sent); cJSON *d = cJSON_CreateObject(); cJSON_AddStringToObject(d, field, t); free(t); sse(g->r, chunk(g, d, NULL)); *sent = e;
}
static int has_type(const cJSON *p, const char *t) {              // schema p allows type t (type string / array, anyOf, oneOf)
  const cJSON *ty = jget(p, "type"); if (cJSON_IsString(ty)) return !strcmp(ty->valuestring, t); if (cJSON_IsArray(ty)) for (const cJSON *x = ty->child; x; x = x->next) if (cJSON_IsString(x) && !strcmp(x->valuestring, t)) return 1;
  for (int k = 0; k < 2; ++k) { const cJSON *a = jget(p, k ? "oneOf" : "anyOf"); if (cJSON_IsArray(a)) for (const cJSON *x = a->child; x; x = x->next) if (has_type(x, t)) return 1; } return 0;
}
static cJSON *arg_value(const cJSON *p, const char *v) {          // the text of one parameter -> JSON value: a string unless it is one whole JSON value
  if (has_type(p, "string")) return !strcmp(v, "null") && has_type(p, "null") ? cJSON_CreateNull() : cJSON_CreateString(v);
  cJSON *j = cJSON_ParseWithOpts(v, NULL, 1); if (!j) return cJSON_CreateString(v);
  if (cJSON_IsNumber(j)) { char *s = cJSON_PrintUnformatted(j); const int same = s && !strcmp(s, v); free(s); if (!same && !has_type(p, "number")) { cJSON_Delete(j); return has_type(p, "integer") && strspn(v, "-0123456789") == strlen(v) && v[v[0] == '-'] != '0' ? cJSON_CreateRaw(v) : cJSON_CreateString(v); } }
  return j;
}
static void tool_done(Gen *g) {                                  // <function=NAME>\n<parameter=K>\nV\n</parameter>... -> OpenAI tool call
  char *s = g->tool.s ? g->tool.s : "", *f = strstr(s, "<function="), *fe = f ? strchr(f, '>') : NULL;
  if (!fe) { sputs(&g->content, "<tool_call>"); sputs(&g->content, s); sputs(&g->content, "</tool_call>"); return; }
  char *name = utf8_dup(f + 10, (size_t)(fe - f - 10)); const cJSON *props = NULL; cJSON *args = cJSON_CreateObject();
  if (cJSON_IsArray(g->tools)) for (const cJSON *t = g->tools->child; t; t = t->next) { const cJSON *fn = jget(t, "function"); const char *n = cJSON_GetStringValue(jget(fn, "name")); if (n && !strcmp(n, name)) props = jget(jget(fn, "parameters"), "properties"); }
  for (char *p = fe; (p = strstr(p, "<parameter="));) {
    char *ke = strchr(p, '>'), *ve = ke ? strstr(ke, "</parameter>") : NULL; if (!ve) break; char *k = utf8_dup(p + 11, (size_t)(ke - p - 11)), *a = ke + 1, *b = ve; if (*a == '\n') ++a; if (b > a && b[-1] == '\n') --b;
    char *v = utf8_dup(a, (size_t)(b - a)); cJSON_AddItemToObject(args, k, arg_value(jget(props, k), v)); free(k); free(v); p = ve + 12;
  }
  char *as = cJSON_PrintUnformatted(args), id[48]; snprintf(id, sizeof id, "call_%s_%d", g->id + 9, g->ntc); cJSON *c = cJSON_CreateObject(), *fn = cJSON_CreateObject(); if (!g->calls) g->calls = cJSON_CreateArray();
  cJSON_AddNumberToObject(c, "index", g->ntc++); cJSON_AddStringToObject(c, "id", id); cJSON_AddStringToObject(c, "type", "function"); cJSON_AddStringToObject(fn, "name", name); cJSON_AddStringToObject(fn, "arguments", as); cJSON_AddItemToObject(c, "function", fn); cJSON_AddItemToArray(g->calls, c);
  free(as); free(name); cJSON_Delete(args);
}
static int gone(Req *r) { char b; const ssize_t k = r->failed ? 0 : recv(r->fd, &b, 1, MSG_PEEK | MSG_DONTWAIT); if (!k || (k < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)) r->failed = 1; return r->failed; }   // closed by the client
static void emit_http(const char *s, int n, void *u) {
  Gen *g = u; if (g->stopped) return; sadd(&g->text, s, (size_t)n); if (gone(g->r)) g_stop = 1;
#define IS(x) (n == (int)sizeof(x) - 1 && !memcmp(s, x, sizeof(x) - 1))
  if (g->mode == 1) { if (IS("</think>")) { while (g->reasoning.n && strchr(" \n", g->reasoning.s[g->reasoning.n - 1])) g->reasoning.s[--g->reasoning.n] = 0; flush_to(g, &g->reasoning, &g->rsent, "reasoning_content", 1); g->mode = 0; return; }
                      sadd(&g->reasoning, s, (size_t)n); flush_to(g, &g->reasoning, &g->rsent, "reasoning_content", 0); return; }
  if (IS("<tool_call>")) { while (g->content.n > g->csent && strchr(" \n", g->content.s[g->content.n - 1])) g->content.s[--g->content.n] = 0; flush_to(g, &g->content, &g->csent, "content", 1); g->mode = 2; g->tool.n = 0; return; }
  if (g->mode == 2) { if (IS("</tool_call>")) { tool_done(g); g->mode = 0; g->fresh = 1; } else sadd(&g->tool, s, (size_t)n); return; }
  if (!g->content.n || g->fresh) { while (n && (*s == '\n' || (*s == ' ' && g->ntc))) { ++s; --n; } if (!n) return; g->fresh = 0; }
  const size_t before = g->content.n; sadd(&g->content, s, (size_t)n); size_t cut = (size_t)-1;
  for (int i = 0; i < g->nstops; ++i) { const size_t l = strlen(g->stops[i]), from = before >= l ? before - l + 1 : 0; char *m = memmem(g->content.s + from, g->content.n - from, g->stops[i], l);
    if (m && (size_t)(m - g->content.s) < cut) cut = (size_t)(m - g->content.s); }
  if (cut != (size_t)-1) { g->content.n = cut; g->content.s[cut] = 0; g->stopped = 1; g_stop = 1; }   // the earliest match
  flush_to(g, &g->content, &g->csent, "content", 0);
}
typedef struct { llama_token *tk; int nh, pos; Str text; Ckpt ck, cs; float *lg; } Conv;   // ck: before the last reply; cs: after the system + tools block
static void conv_zero(Conv *c) { chat_reset(); c->pos = c->nh = 0; c->ck.pos = c->cs.pos = 0; c->text.n = 0; }
static double jnum(const cJSON *o, const char *k, double d) { const cJSON *v = jget(o, k); return cJSON_IsNumber(v) ? v->valuedouble : d; }
static int jint(const cJSON *o, const char *k, double d) { const double v = jnum(o, k, d); return v >= 2147483647.0 ? 2147483647 : v <= -2147483647.0 ? -2147483647 : (int)v; }
// While the prompt is read (a picture: 20 s to a minute): notice a client that left, and tell a page that is shown a new picture how far it is, as SSE comments (": read 120 of 286"), which other clients skip
static struct { Req *r; int show, base, all; double t; } g_rd;
static void read_tick(int done, int total) {
  (void)total; if (!g_rd.r) return; if (gone(g_rd.r)) { g_stop = 1; return; } if (!g_rd.show || now_ms() - g_rd.t < 700) return;
  g_rd.t = now_ms(); sendf(g_rd.r, ": read %d of %d\n\n", g_rd.base + done, g_rd.all);
}
static void handle_chat_(Req *r, Conv *c, const struct llama_vocab *vocab, float dtemp, int dtopk, PicL *pl) {
  cJSON *b = r->body ? cJSON_Parse(r->body) : NULL; if (!b) { send_err(r, 400, "invalid JSON body"); return; }
  int think = cJSON_IsTrue(jget(jget(b, "chat_template_kwargs"), "enable_thinking")); { const char *e = cJSON_GetStringValue(jget(b, "reasoning_effort")); if (e) think = strcmp(e, "none") != 0; }
  Str T = { 0 }; const char *err = render(jget(b, "messages"), jget(b, "tools"), think, &T, pl); if (!err && T.n + 8 >= (size_t)g_ctx && (T.n > (size_t)g_ctx * 32 || ((!c->text.n || T.n <= c->text.n || memcmp(T.s, c->text.s, c->text.n)) && 8 - llama_tokenize(vocab, T.s, (int)T.n, NULL, 0, false, true) >= g_ctx))) err = "the conversation does not fit the context";   // before the loaded state is touched
  if (err) { send_err(r, 400, err); free(T.s); cJSON_Delete(b); return; }
  // continue where the text matches: whole state, then the checkpoint before the last reply, else from the start
  size_t keep = 0; int again = 0; const char *how = "from the start"; size_t st = c->text.n; while (st && strchr(" \n", c->text.s[st - 1])) --st;   // the template trims replies
  enum { ZERO, CONT, CK, CS } at = ZERO;                          // first only decide: a picture that cannot be read must not cost the loaded state
#define SAME(len) (!memcmp(T.s, c->text.s, (len)) && pics_same(pl, (len)))
  if (c->pos && c->pos == c->nh && c->text.n && T.n > c->text.n && SAME(c->text.n)) { at = CONT; keep = c->text.n; how = "continued"; }
  else if (c->pos && c->pos == c->nh && st > (c->ck.pos ? c->ck.text : 0) && T.n > st && SAME(st) && !strncmp(T.s + st, "<|im_end|>", 10)) { at = CONT; keep = st; how = "continued"; }
  else if (c->ck.pos && T.n >= c->ck.text && SAME(c->ck.text)) { at = CK; keep = c->ck.text; again = T.n == keep; how = again ? "same prompt again" : "from the checkpoint"; }
  else if (c->cs.pos && T.n > c->cs.text && SAME(c->cs.text)) { at = CS; keep = c->cs.text; how = "new chat, same instructions"; }
  for (int k = 0; k < pl->n; ++k) if (pl->v[k].p.off >= keep) {  // new pictures -> rows (the encoder process has ended before the 27B goes on)
    char msg[256]; const int sc = vis_rows(r, pl, &pl->v[k], msg, sizeof msg); if (sc) { if (sc > 0) send_err(r, sc, msg); else fprintf(stderr, "[serve] client gone while its picture was encoded\n"); free(T.s); cJSON_Delete(b); return; } }
  picl_bytes(pl);
  if (at == CK) { ck_copy(&c->ck, 0); g_redo_n = 0; c->pos = c->nh = c->ck.pos; pics_cut(c->pos); }
  else if (at == CS) { ck_copy(&c->cs, 0); g_redo_n = 0; c->pos = c->nh = c->cs.pos; c->ck.pos = 0; pics_cut(c->pos); }
  else if (at == ZERO) conv_zero(c);
  size_t sys = 0; if (!keep && !strncmp(T.s, "<|im_start|>system\n", 19)) { char *e = strstr(T.s, "<|im_end|>\n"); if (e && e[11]) sys = (size_t)(e - T.s) + 11; }   // read this block first, then a checkpoint
  const int ns = sys ? llama_tokenize(vocab, T.s, (int)sys, c->tk, g_ctx, false, true) : 0;
  int n = again ? 0 : ns < 0 ? -1 : tok_span(vocab, T.s, keep + sys, T.n, pl, c->tk + c->nh + ns, g_ctx - c->nh - ns, c->nh + ns); if (n > 0) n += ns;
  if (n < 0 || (!n && !again) || c->nh + n + 8 >= g_ctx) { send_err(r, 400, "the conversation does not fit the context"); if (keep) c->text.n = keep; else conv_zero(c); free(T.s); cJSON_Delete(b); return; }
  if (g_natt > 0 && !natt_reserve(c->nh + n + MAXB)) { send_err(r, 503, "not enough memory for more context"); if (keep) c->text.n = keep; else conv_zero(c); free(T.s); cJSON_Delete(b); return; }   // nothing was read yet: the old state stays
  Gen g = { 0 }; g.r = r; g.stream = cJSON_IsTrue(jget(b, "stream")); g.created = (long)time(NULL); g.mode = think; g.tools = jget(b, "tools"); snprintf(g.id, sizeof g.id, "chatcmpl-%08x%06x", (unsigned)rand(), (unsigned)c->nh); sadd(&g.content, "", 0); sadd(&g.text, "", 0);
  const cJSON *sp = jget(b, "stop"); if (cJSON_IsString(sp) && *sp->valuestring) g.stops[g.nstops++] = sp->valuestring; else if (cJSON_IsArray(sp)) for (const cJSON *x = sp->child; x && g.nstops < 8; x = x->next) if (cJSON_IsString(x) && *x->valuestring) g.stops[g.nstops++] = x->valuestring;
  for (int i = 0; i < g.nstops; ++i) if ((int)strlen(g.stops[i]) - 1 > g.hold) g.hold = (int)strlen(g.stops[i]) - 1;
  if (g.stream) { send_head(r, 200, "text/event-stream", -1, NULL); cJSON *d = cJSON_CreateObject(); cJSON_AddStringToObject(d, "role", "assistant"); cJSON_AddStringToObject(d, "content", ""); sse(r, chunk(&g, d, NULL)); }
  for (int k = 0; k < pl->n; ++k) if (pl->v[k].p.off >= keep && g_npic < MAXPIC) { g_pemb[g_npic] = pl->v[k].e; g_pic[g_npic++] = pl->v[k].p; }
  const int from = c->pos; c->nh += n; const double t0 = now_ms(); g_stop = 0; if (g_quit) g_stop = 1; int rc = 0;
  g_rd.r = r; g_rd.show = 0; g_rd.base = 0; g_rd.all = n; g_rd.t = 0; for (int k = 0; k < pl->n; ++k) if (pl->v[k].p.off >= keep) g_rd.show = g.stream; g_tick = read_tick;
  if (again) { memcpy(c->lg, c->ck.lg, sizeof(float) * g_nv); if (g_ds) { const int b0 = g_pf_ok ? g_pbase : c->pos; dspark_reset(g_ds, b0); if (g_ds_npu) dsn_reset(b0); if (g_pf_ok) ds_ctx(g_pfeat, c->pos - g_pbase, g_pbase); } }   // g_pfeat still holds this prompt's window
  else {
    if (ns) { rc = chat_prefill(c->tk, 0, ns, NULL); if (!rc) { ck_copy(&c->cs, 1); c->cs.pos = ns; c->cs.text = sys; g_rd.base = ns; } }
    if (!rc) rc = chat_prefill(c->tk, from + ns, c->nh, c->lg);
  }
  g_tick = NULL; g_rd.r = NULL; for (int k = 0; k < g_npic; ++k) g_pemb[k] = NULL;             // read
  if (rc) {
    if (rc == -2) fprintf(stderr, "[serve] stopped while reading%s after %.1f s\n", r->failed ? " (client gone)" : "", (now_ms() - t0) / 1e3);
    if (rc == -2 && at != ZERO && (c->ck.pos || c->cs.pos)) { c->pos = c->nh = 0; pics_cut(c->ck.pos ? c->ck.pos : c->cs.pos); }   // rows, text and checkpoints before this message are untouched: the next request starts at the checkpoint
    else conv_zero(c); const char *em = rc == -1 ? "not enough memory for more context" : rc == -3 ? "a picture is missing" : "stopped"; if (!g.stream) send_err(r, 500, em); else { cJSON *j = cJSON_CreateObject(); cJSON_AddStringToObject(cJSON_AddObjectToObject(j, "error"), "message", em); sse(r, j); } free(T.s); free(g.content.s); free(g.text.s); cJSON_Delete(b); return; }
  c->pos = c->nh; const int npr = c->nh; c->text.n = 0; sadd(&c->text, T.s, T.n); if (!again) { ck_copy(&c->ck, 1); if (!c->ck.lg) c->ck.lg = malloc(sizeof(float) * g_nv); memcpy(c->ck.lg, c->lg, sizeof(float) * g_nv); } c->ck.pos = c->pos; c->ck.text = T.n; free(T.s); const double t1 = now_ms();
  int maxt = jint(b, "max_completion_tokens", jnum(b, "max_tokens", 4096)); if (maxt < 1) maxt = 4096; const float temp = (float)jnum(b, "temperature", dtemp); int topk = jint(b, "top_k", dtopk); if (topk < 1) topk = 256;   /* 0 and -1 mean "no top-k" for other servers */ g_topp = (float)jnum(b, "top_p", 1.0);
  unsigned seed = (unsigned)jint(b, "seed", time(NULL) & 0x7fffffff); if (gone(r)) g_stop = 1;   // left while the prompt was read: keep the checkpoint, write nothing
  GenStat s = chat_gen(vocab, c->tk, &c->nh, &c->pos, c->lg, maxt, temp, topk, &seed, emit_http, &g); g_topp = 1; const double t2 = now_ms();
  if (g.stopped || s.why != 1) c->pos = c->nh = -1;              // state holds text the client never saw, or an unfinished reply: next request starts at the checkpoint
  else sadd(&c->text, g.text.s, g.text.n);
  if (c->pos < 0) { c->pos = c->nh = 0; }
  const char *fin = g.ntc ? "tool_calls" : s.why == 1 || g.stopped ? "stop" : "length"; if (g.mode == 2) { sputs(&g.content, "<tool_call>"); if (g.tool.n) sadd(&g.content, g.tool.s, g.tool.n); }
  fprintf(stderr, "[serve] %s: %d of %d tokens read in %.2f s (%.1f tok/s), wrote %d in %.2f s (%.2f tok/s), drafts %d of %d, %s%s\n", how, npr - from, npr, (t1 - t0) / 1e3, 1e3 * (npr - from) / (t1 - t0), s.ngen, (t2 - t1) / 1e3, 1e3 * s.ngen / (t2 - t1), s.nacc, s.ndraft, fin, r->failed ? " (client gone)" : "");
  cJSON *us = cJSON_CreateObject(), *tm = cJSON_CreateObject(); cJSON_AddNumberToObject(us, "prompt_tokens", npr); cJSON_AddNumberToObject(us, "completion_tokens", s.ngen); cJSON_AddNumberToObject(us, "total_tokens", npr + s.ngen);
  cJSON_AddNumberToObject(tm, "cache_n", from); cJSON_AddNumberToObject(tm, "prompt_n", npr - from); cJSON_AddNumberToObject(tm, "prompt_ms", t1 - t0); cJSON_AddNumberToObject(tm, "prompt_per_second", 1e3 * (npr - from) / (t1 - t0)); cJSON_AddNumberToObject(tm, "predicted_n", s.ngen); cJSON_AddNumberToObject(tm, "predicted_ms", t2 - t1); cJSON_AddNumberToObject(tm, "predicted_per_second", 1e3 * s.ngen / (t2 - t1));
  if (pl->nenc) { cJSON_AddNumberToObject(tm, "picture_n", pl->nenc); cJSON_AddNumberToObject(tm, "picture_ms", pl->ms); }
  if (g.stream) {
    flush_to(&g, &g.reasoning, &g.rsent, "reasoning_content", 1); flush_to(&g, &g.content, &g.csent, "content", 1);
    if (g.calls) { cJSON *d = cJSON_CreateObject(); cJSON_AddItemToObject(d, "tool_calls", g.calls); g.calls = NULL; sse(r, chunk(&g, d, NULL)); }
    cJSON *j = chunk(&g, cJSON_CreateObject(), fin); cJSON_AddItemToObject(j, "usage", us); cJSON_AddItemToObject(j, "timings", tm); sse(r, j); send_all(r, "data: [DONE]\n\n", 14);
  } else {
    cJSON *j = cJSON_CreateObject(), *ch = cJSON_CreateObject(), *m = cJSON_CreateObject(); cJSON_AddStringToObject(j, "id", g.id); cJSON_AddStringToObject(j, "object", "chat.completion"); cJSON_AddNumberToObject(j, "created", (double)g.created); cJSON_AddStringToObject(j, "model", ALIAS);
    cJSON_AddNumberToObject(ch, "index", 0); cJSON_AddStringToObject(m, "role", "assistant"); { char *u = utf8_dup(g.content.s, g.content.n); cJSON_AddStringToObject(m, "content", u); free(u); if (g.reasoning.n) { u = utf8_dup(g.reasoning.s, g.reasoning.n); cJSON_AddStringToObject(m, "reasoning_content", u); free(u); } }
    if (g.calls) { cJSON_AddItemToObject(m, "tool_calls", g.calls); g.calls = NULL; } cJSON_AddItemToObject(ch, "message", m); cJSON_AddStringToObject(ch, "finish_reason", fin); cJSON_AddItemToArray(cJSON_AddArrayToObject(j, "choices"), ch);
    cJSON_AddItemToObject(j, "usage", us); cJSON_AddItemToObject(j, "timings", tm); send_json(r, 200, j);
  }
  free(g.content.s); free(g.reasoning.s); free(g.tool.s); free(g.text.s); cJSON_Delete(b);
}
static void handle_chat(Req *r, Conv *c, const struct llama_vocab *vocab, float dtemp, int dtopk) { PicL pl = { 0 }; handle_chat_(r, c, vocab, dtemp, dtopk, &pl); picl_bytes(&pl); pc_trim(); }
static void on_quit(int s) { static time_t t; (void)s; if (g_quit && time(NULL) - t > 2) _exit(1); if (!g_quit) t = time(NULL); g_quit = 1; g_stop = 1; }
static void handle(Req *r, Conv *c, const struct llama_vocab *vocab, float temp, int topk) {   // one request
  char *q = strchr(r->path, '?'); if (q) *q = 0; const int get = !strcmp(r->method, "GET"), post = !strcmp(r->method, "POST");
  if (r->deny) { send_err(r, 403, "local clients only"); return; }
  if (get && (!strcmp(r->path, "/") || !strcmp(r->path, "/index.html"))) {   // no token needed: the page holds nothing private, its requests do need it
    const long n = (long)(webui_end - webui); send_head(r, 200, "text/html; charset=utf-8", n, "Cache-Control: no-cache\r\nX-Frame-Options: DENY\r\nX-Content-Type-Options: nosniff\r\nReferrer-Policy: no-referrer\r\n"
      "Content-Security-Policy: default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; img-src data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'\r\n"); send_all(r, webui, (size_t)n); return; }
  if (get && !strcmp(r->path, "/favicon.ico")) { send_head(r, 204, NULL, 0, NULL); return; }
  if (get && (!strcmp(r->path, "/health") || !strcmp(r->path, "/v1/health"))) { cJSON *j = cJSON_CreateObject(); cJSON_AddStringToObject(j, "status", "ok"); send_json(r, 200, j); return; }
  if (!r->auth) { send_err(r, 401, "token needed (Authorization: Bearer)"); return; }
  if (post) npu_wake(1);
  if (get && (!strcmp(r->path, "/v1/models") || !strcmp(r->path, "/models"))) {
    cJSON *j = cJSON_CreateObject(), *m = cJSON_CreateObject(), *me; cJSON_AddStringToObject(j, "object", "list"); cJSON_AddStringToObject(m, "id", ALIAS); cJSON_AddStringToObject(m, "object", "model"); cJSON_AddStringToObject(m, "owned_by", "local"); me = cJSON_AddObjectToObject(m, "meta"); cJSON_AddNumberToObject(me, "n_ctx", g_ctx); cJSON_AddBoolToObject(me, "pictures", !g_vis_no);
    cJSON_AddItemToArray(cJSON_AddArrayToObject(j, "data"), m); send_json(r, 200, j); }
  else if (post && (!strcmp(r->path, "/v1/chat/completions") || !strcmp(r->path, "/chat/completions"))) handle_chat(r, c, vocab, temp, topk);
  else if (post && (!strcmp(r->path, "/state/save") || !strcmp(r->path, "/state/load"))) {   // {"name": "..."}
      cJSON *b = r->body ? cJSON_Parse(r->body) : NULL; const char *nm = cJSON_GetStringValue(jget(b, "name")), *e = nm ? NULL : "name missing"; const int sv = r->path[7] == 's'; const double t0 = now_ms();
      if (!e && sv) e = c->pos && c->pos == c->nh ? state_save(nm, c->tk, c->nh, c->pos, c->text.s, c->text.n) : "no finished reply to save";
      else if (!e) { char *tx = NULL; size_t tn = 0; e = state_load(nm, c->tk, &c->nh, &c->pos, &tx, &tn); if (!e || !c->pos) { c->ck.pos = c->cs.pos = 0; c->text.n = 0; } if (!e) { sadd(&c->text, tx, tn); free(tx); if (!tn) { conv_zero(c); e = "saved in the terminal chat, which keeps no text: load it there"; } } }
      if (e) send_err(r, 400, e); else { cJSON *j = cJSON_CreateObject(); cJSON_AddStringToObject(j, "status", "ok"); cJSON_AddNumberToObject(j, "tokens", c->pos); cJSON_AddNumberToObject(j, "ms", now_ms() - t0); send_json(r, 200, j); }
      cJSON_Delete(b); }
  else send_err(r, 404, "no such route");
}
static int serve(const struct llama_vocab *vocab, int port, float temp, int topk) {
  Conv c = { 0 }; c.tk = malloc(sizeof(llama_token) * (g_ctx + 64)); c.lg = malloc(sizeof(float) * g_nv); sadd(&c.text, "", 0);
  int s = socket(AF_INET, SOCK_STREAM, 0), one = 1; setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one); struct sockaddr_in a = { 0 }; a.sin_family = AF_INET; a.sin_port = htons((uint16_t)port); inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
  if (bind(s, (struct sockaddr *)&a, sizeof a) || listen(s, 8)) { perror("bind/listen"); return 3; }
  struct sigaction sa = { 0 }; sa.sa_handler = on_quit; sigemptyset(&sa.sa_mask); sigaction(SIGINT, &sa, NULL); sigaction(SIGTERM, &sa, NULL); signal(SIGPIPE, SIG_IGN); srand((unsigned)time(NULL));   // no SA_RESTART: accept() must return
  fprintf(stderr, "[serve] listening on http://127.0.0.1:%d (model %s, context %d)\n", port, ALIAS, g_ctx);
  const int idle = getenv("BN_IDLE_MS") ? atoi(getenv("BN_IDLE_MS")) : 3000, quit = getenv("BN_QUIT_MS") ? atoi(getenv("BN_QUIT_MS")) : 0; double heard = now_ms();   // BN_QUIT_MS > 0: stop by itself after this long without any request (an open page asks every 15 s)
  // Browsers open spare connections and leave them silent: those wait in w[] (2 s at most) while the ones that have something to say are served.
  enum { NW = 64 }; struct { int fd; double t; } w[NW]; int nw = 0; double last = now_ms();
  while (!g_quit) {
    struct pollfd pf[NW + 1]; pf[0] = (struct pollfd){ s, nw < NW ? POLLIN : 0, 0 }; for (int i = 0; i < nw; ++i) pf[i + 1] = (struct pollfd){ w[i].fd, POLLIN, 0 };
    const int n0 = nw, k = poll(pf, (nfds_t)nw + 1, nw ? 200 : g_awake ? idle : quit > 0 ? 1000 : -1); if (k < 0) { if (errno != EINTR) { perror("poll"); usleep(100000); } continue; }
    if (quit > 0 && !nw && !pf[0].revents && now_ms() - heard > quit) { fprintf(stderr, "[serve] no request for %d s\n", quit / 1000); break; }
    if (g_awake && now_ms() - last >= idle) npu_wake(0);           // nobody asked for a while: let the NPU and the memory clock rest
    if (pf[0].revents) {
      const int fd = accept(s, NULL, NULL); if (fd < 0) { if (errno != EINTR) { perror("accept"); if (errno == EBADF || errno == EINVAL || errno == ENOTSOCK) break; usleep(100000); } }
      else { setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one); struct timeval rt = { 2, 0 }, wt = { 30, 0 }; setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &rt, sizeof rt); setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &wt, sizeof wt); w[nw].fd = fd; w[nw++].t = now_ms(); }
    }
    for (int i = 0; i < n0 && !g_quit; ++i) if (pf[i + 1].revents) {
      Req r = { 0 }; r.fd = w[i].fd; w[i].fd = -1; const int rc = read_request(&r); if (rc >= 0) heard = now_ms(); const int post = !rc && !strcmp(r.method, "POST");
      if (rc > 0) send_err(&r, rc, rc == 411 ? "send a Content-Length (no chunked bodies)" : "bad request"); else if (!rc) handle(&r, &c, vocab, temp, topk);
      if (post) { last = heard = now_ms(); for (int q = 0; q < nw; ++q) w[q].t = now_ms(); }   // the others could not be heard during a long answer
      free(r.body); close(r.fd);
    }
    int m = 0; for (int i = 0; i < nw; ++i) { if (w[i].fd < 0) continue; if (now_ms() - w[i].t > 2000) { struct pollfd q = { w[i].fd, POLLIN, 0 }; if (poll(&q, 1, 0) <= 0) { close(w[i].fd); continue; } } w[m++] = w[i]; } nw = m;
  }
  for (int i = 0; i < nw; ++i) close(w[i].fd);
  fprintf(stderr, "[serve] stopped\n"); return 0;
}
