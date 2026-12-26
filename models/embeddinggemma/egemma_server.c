// egemma_server — OpenAI-compatible /v1/embeddings for EmbeddingGemma-300M on the G6 NPU, all C, no LiteRT, no Python.
// The model's AOT program (desc + params split from the G6 .tflite by tools/split_program) runs through libnpu_g6;
// tokenization = common/spm_bpe.c (Gemma SentencePiece). Drop-in for the old Python :8101 server: same endpoints, same
// prefixes ("task: search result | query: " / "title: none | text: "), <bos> ids <eos>, zero-padded, L2-normalized output.
//   egemma_server <sentencepiece.model> <port> <host> <split dir> [split dir ...]
// Several split dirs = sequence-length buckets (EmbeddingGemma seq256/512/1024/2048 give the same embedding for the same
// tokens); each input runs on the smallest bucket that holds <bos> ids <eos>, longer inputs are truncated to the largest.
// Env EGEMMA_MODEL_ID overrides the reported model id (default embeddinggemma-300m-seq512-g6npu, what OpenClaw indexed).
// Run as root (NPU) as a child of the supervisor's shell (not exec'd over it): runit can't signal a root process,
// so the server exits via PR_SET_PDEATHSIG when that shell is stopped. Takes no cross-process NPU lock (long-running service; sets G6_NOLOCK=1). The NPU wake lock is
// held only while a request is being served (idle power).
#include <poll.h>
#include "npu_g6.h"
#include "spm_bpe.h"
#include <arpa/inet.h>
#include <errno.h>
#include <math.h>
#include <netinet/in.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <signal.h>
#include <sys/time.h>
#include <unistd.h>

static const char *MODEL_ID = "embeddinggemma-300m-seq512-g6npu";
typedef struct { void *g; g6_buf *in, *out; int cap; long used; } bucket;
static bucket BK[8]; static int NBK;
static const char *PFX_QUERY = "task: search result | query: ", *PFX_DOC = "title: none | text: ";
static g6_dev *DEV; static spm *SP; static int CAP, DIM;
static pthread_mutex_t MU = PTHREAD_MUTEX_INITIALIZER;
static long ST_REQ, ST_INP, ST_TRUNC;

// ---------------------------------------------------------------- growable string
typedef struct { char *s; size_t n, cap; } sb;
static void sb_put(sb *b, const char *s, size_t n) {
  if (b->n + n + 1 > b->cap) { b->cap = (b->n + n + 1) * 2; b->s = realloc(b->s, b->cap); }
  memcpy(b->s + b->n, s, n); b->n += n; b->s[b->n] = 0;
}
static void sb_printf(sb *b, const char *fmt, ...) {
  char tmp[512]; va_list ap; va_start(ap, fmt); int n = vsnprintf(tmp, sizeof tmp, fmt, ap); va_end(ap);
  if (n < (int)sizeof tmp) { sb_put(b, tmp, n); return; }
  char *big = malloc(n + 1); va_start(ap, fmt); vsnprintf(big, n + 1, fmt, ap); va_end(ap); sb_put(b, big, n); free(big);
}

// ---------------------------------------------------------------- minimal JSON (request side)
typedef struct { const char *p, *e; int depth; } js;
static void jws(js *j) { while (j->p < j->e && (*j->p == ' ' || *j->p == '\n' || *j->p == '\r' || *j->p == '\t')) j->p++; }
static int hex4(const char *p) { int v = 0; for (int i = 0; i < 4; ++i) { char c = p[i]; v <<= 4; if (c >= '0' && c <= '9') v |= c - '0'; else if (c >= 'a' && c <= 'f') v |= c - 'a' + 10; else if (c >= 'A' && c <= 'F') v |= c - 'A' + 10; else return -1; } return v; }
static void put_utf8(sb *b, unsigned cp) {
  char u[4]; int n;
  if (cp < 0x80) { u[0] = (char)cp; n = 1; }
  else if (cp < 0x800) { u[0] = (char)(0xC0 | cp >> 6); u[1] = (char)(0x80 | (cp & 63)); n = 2; }
  else if (cp < 0x10000) { u[0] = (char)(0xE0 | cp >> 12); u[1] = (char)(0x80 | ((cp >> 6) & 63)); u[2] = (char)(0x80 | (cp & 63)); n = 3; }
  else { u[0] = (char)(0xF0 | cp >> 18); u[1] = (char)(0x80 | ((cp >> 12) & 63)); u[2] = (char)(0x80 | ((cp >> 6) & 63)); u[3] = (char)(0x80 | (cp & 63)); n = 4; }
  sb_put(b, u, n);
}
static int jstr(js *j, sb *out) {                     // decodes a JSON string into out (appends); 0 ok
  if (j->p >= j->e || *j->p != '"') return -1; j->p++;
  while (j->p < j->e && *j->p != '"') {
    if (*j->p != '\\') { const char *s = j->p; while (j->p < j->e && *j->p != '"' && *j->p != '\\') j->p++; sb_put(out, s, j->p - s); continue; }
    if (++j->p >= j->e) return -1; char c = *j->p++;
    switch (c) {
      case 'n': sb_put(out, "\n", 1); break; case 't': sb_put(out, "\t", 1); break; case 'r': sb_put(out, "\r", 1); break;
      case 'b': sb_put(out, "\b", 1); break; case 'f': sb_put(out, "\f", 1); break;
      case 'u': {
        if (j->e - j->p < 4) return -1; int cp = hex4(j->p); if (cp < 0) return -1; j->p += 4;
        if (cp >= 0xD800 && cp < 0xDC00 && j->e - j->p >= 6 && j->p[0] == '\\' && j->p[1] == 'u') {
          int lo = hex4(j->p + 2); if (lo >= 0xDC00 && lo < 0xE000) { cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00); j->p += 6; }
        }
        put_utf8(out, (unsigned)cp); break;
      }
      default: sb_put(out, &c, 1);
    }
  }
  if (j->p >= j->e) return -1; j->p++; return 0;
}
static int jskip_(js *j);
static int jskip(js *j) { if (j->depth >= 64) return -1; ++j->depth; const int r = jskip_(j); --j->depth; return r; }   // skip any value
static int jskip_(js *j) {
  jws(j); if (j->p >= j->e) return -1; char c = *j->p;
  if (c == '"') { sb t = {0}; int r = jstr(j, &t); free(t.s); return r; }
  if (c == '{' || c == '[') {
    char close = c == '{' ? '}' : ']'; j->p++; jws(j); if (j->p < j->e && *j->p == close) { j->p++; return 0; }
    for (;;) {
      if (c == '{') { sb t = {0}; jws(j); if (jstr(j, &t)) { free(t.s); return -1; } free(t.s); jws(j); if (j->p >= j->e || *j->p != ':') return -1; j->p++; }
      if (jskip(j)) return -1; jws(j); if (j->p >= j->e) return -1;
      if (*j->p == ',') { j->p++; continue; } if (*j->p == close) { j->p++; return 0; } return -1;
    }
  }
  while (j->p < j->e && !strchr(",}] \n\r\t", *j->p)) j->p++; return 0;
}
typedef struct { sb *texts; int n; int token_input; char input_type[32]; } ereq;
static int parse_req(const char *body, size_t len, ereq *r) {
  js j = {body, body + len, 0}; memset(r, 0, sizeof *r); strcpy(r->input_type, "document");
  jws(&j); if (j.p >= j.e || *j.p != '{') return -1; j.p++; jws(&j); if (j.p < j.e && *j.p == '}') return 0;
  for (;;) {
    sb key = {0}; jws(&j); if (jstr(&j, &key)) { free(key.s); return -1; } jws(&j); if (j.p >= j.e || *j.p != ':') { free(key.s); return -1; } j.p++; jws(&j);
    int is_input = key.s && !strcmp(key.s, "input"); if (is_input && r->texts) { free(key.s); return -1; } int is_type = key.s && !strcmp(key.s, "input_type"); free(key.s);
    if (is_input && j.p < j.e && *j.p == '"') { r->texts = calloc(1, sizeof(sb)); r->n = 1; if (jstr(&j, &r->texts[0])) return -1; sb_put(&r->texts[0], "", 0); }
    else if (is_input && j.p < j.e && *j.p == '[') {
      j.p++; int cap = 8; r->texts = calloc(cap, sizeof(sb)); jws(&j);
      if (j.p < j.e && *j.p == ']') j.p++;
      else for (;;) {
        jws(&j); if (j.p < j.e && *j.p != '"') { r->token_input = 1; if (jskip(&j)) return -1; }
        else { if (r->n == cap) { cap *= 2; r->texts = realloc(r->texts, cap * sizeof(sb)); memset(r->texts + r->n, 0, (cap - r->n) * sizeof(sb)); }
               if (jstr(&j, &r->texts[r->n])) return -1; sb_put(&r->texts[r->n], "", 0); r->n++; }
        jws(&j); if (j.p < j.e && *j.p == ',') { j.p++; continue; } if (j.p < j.e && *j.p == ']') { j.p++; break; } return -1;
      }
    } else if (is_type && j.p < j.e && *j.p == '"') { sb t = {0}; if (jstr(&j, &t)) { free(t.s); return -1; } snprintf(r->input_type, sizeof r->input_type, "%s", t.s ? t.s : ""); free(t.s); }
    else if (jskip(&j)) return -1;
    jws(&j); if (j.p < j.e && *j.p == ',') { j.p++; continue; } if (j.p < j.e && *j.p == '}') return 0; return -1;
  }
}
static void free_req(ereq *r) { for (int i = 0; i < r->n; ++i) free(r->texts[i].s); free(r->texts); }

// ---------------------------------------------------------------- NPU embedding (caller holds MU)
static int embed_one(const char *text, size_t len, const char *input_type, float *out, int *ntok) {
  if (len > (size_t)CAP * 256) { len = (size_t)CAP * 256; while (len && ((unsigned char)text[len] & 0xC0) == 0x80) --len; }
  const char *pf = !strcmp(input_type, "query") ? PFX_QUERY : PFX_DOC; size_t pl = strlen(pf);
  char *t = malloc(pl + len + 1); memcpy(t, pf, pl); memcpy(t + pl, text, len); t[pl + len] = 0;
  int32_t *tmp = malloc(sizeof(int32_t) * (pl + len + 8)); int n = spm_encode(SP, t, (int)(pl + len), tmp, (int)(pl + len + 8)); free(t);
  if (n > CAP - 2) { ST_TRUNC++; n = CAP - 2; }
  bucket *b = &BK[NBK - 1]; for (int i = 0; i < NBK; ++i) if (BK[i].cap >= n + 2) { b = &BK[i]; break; }
  b->used++; int32_t *ids = (int32_t *)b->in->host; memset(ids, 0, b->in->size);
  ids[0] = spm_bos(SP); memcpy(ids + 1, tmp, sizeof(int32_t) * n); ids[n + 1] = spm_eos(SP); free(tmp); *ntok = n + 2;
  if (g6_flush(b->in)) return -1;
  void *rq = g6_submit(DEV, b->g, &b->in, 1, &b->out, 1); if (!rq || g6_wait(rq)) return -1; if (g6_invalidate(b->out)) return -1;
  const float *y = (const float *)b->out->host; double s = 0; for (int i = 0; i < DIM; ++i) s += (double)y[i] * y[i]; if (!isfinite(s)) return -1;
  float k = s > 0 ? (float)(1.0 / sqrt(s)) : 1.f; for (int i = 0; i < DIM; ++i) out[i] = y[i] * k; return 0;
}

// ---------------------------------------------------------------- HTTP
static int send_all(int fd, const char *p, size_t n) { while (n) { ssize_t w = send(fd, p, n, MSG_NOSIGNAL); if (w <= 0) return -1; p += w; n -= w; } return 0; }
static int respond(int fd, int code, const sb *body, int keep) {
  const char *msg = code == 200 ? "OK" : code == 400 ? "Bad Request" : code == 403 ? "Forbidden" : code == 404 ? "Not Found" : code == 413 ? "Payload Too Large" : "Internal Server Error";
  char h[256]; int n = snprintf(h, sizeof h, "HTTP/1.1 %d %s\r\nContent-Type: application/json\r\nContent-Length: %zu\r\nConnection: %s\r\n\r\n", code, msg, body->n, keep ? "keep-alive" : "close");
  return send_all(fd, h, n) || send_all(fd, body->s ? body->s : "", body->n);
}
static void err_body(sb *b, const char *m) { b->n = 0; sb_printf(b, "{\"error\":{\"message\":\"%s\"}}", m); }
enum { MAX_INPUTS = 2048 };   // like OpenAI's API; other requests wait while one is running
static void handle_embeddings(const char *body, size_t len, sb *out, int *code) {
  ereq r; if (parse_req(body, len, &r)) { free_req(&r); *code = 400; err_body(out, "invalid JSON body"); return; }
  if (r.token_input) { free_req(&r); *code = 400; err_body(out, "token-array input not supported"); return; }
  if (r.n > MAX_INPUTS) { free_req(&r); *code = 400; err_body(out, "too many inputs in one request (2048 at most)"); return; }
  float *v = malloc(sizeof(float) * DIM); long total = 0; *code = 200;
  sb_put(out, "{\"object\":\"list\",\"data\":[", 25);
  pthread_mutex_lock(&MU); ST_REQ++; g6_wake(DEV, 1);
  for (int i = 0; i < r.n; ++i) {
    int nt = 0; ST_INP++;
    if (embed_one(r.texts[i].s ? r.texts[i].s : "", r.texts[i].n, r.input_type, v, &nt)) { *code = 500; break; }
    total += nt; sb_printf(out, "%s{\"object\":\"embedding\",\"index\":%d,\"embedding\":[", i ? "," : "", i);
    for (int k = 0; k < DIM; ++k) sb_printf(out, k ? ",%.8g" : "%.8g", v[k]); sb_put(out, "]}", 2);
  }
  g6_wake(DEV, 0); pthread_mutex_unlock(&MU);
  if (*code != 200) err_body(out, "NPU run failed");
  else sb_printf(out, "],\"model\":\"%s\",\"usage\":{\"prompt_tokens\":%ld,\"total_tokens\":%ld}}", MODEL_ID, total, total);
  free(v); free_req(&r);
}
// on-demand mode (EGEMMA_IDLE_EXIT=<s>): exit when no request has been active for that long, freeing the NPU buffers
static int ACTIVE; static double LAST_MS;
static int in_list(const char *l, const char *s, size_t n) { for (; l && *l;) { while (*l == ',' || *l == ' ') ++l; const size_t k = strcspn(l, ", "); if (k && k == n && !strncasecmp(l, s, n)) return 1; l += k; } return 0; }
static int name_local(const char *h, size_t n) { return (n == 9 && (!strncasecmp(h, "localhost", 9) || !strncmp(h, "127.0.0.1", 9))) || (n == 5 && !strncmp(h, "[::1]", 5)); }
static size_t name_len(const char *h) { return *h == '[' ? strcspn(h, "]\r ") + 1 : strcspn(h, ":/\r "); }
static int origin_ok(const char *o) { const size_t n = strcspn(o, "\r "); if (in_list(getenv("EGEMMA_CORS"), o, n)) return 1; const char *h = !strncasecmp(o, "http://", 7) ? o + 7 : !strncasecmp(o, "https://", 8) ? o + 8 : NULL; return h && name_local(h, name_len(h)); }
static int host_ok(const char *h) { const size_t n = name_len(h); char t[64]; struct in_addr a; if (!n || *h == '[' || name_local(h, n) || in_list(getenv("EGEMMA_HOSTS"), h, n)) return 1; if (n >= sizeof t) return 0; memcpy(t, h, n); t[n] = 0; return inet_pton(AF_INET, t, &a) == 1; }
static void *conn_thread_body(void *arg);
static void *conn_thread(void *arg) {
  __atomic_add_fetch(&ACTIVE, 1, __ATOMIC_SEQ_CST);
  void *r = conn_thread_body(arg);
  LAST_MS = g6_now_ms(); __atomic_sub_fetch(&ACTIVE, 1, __ATOMIC_SEQ_CST);
  return r;
}
static void *conn_thread_body(void *arg) {
  int fd = (int)(intptr_t)arg; struct timeval tv = {60, 0}; setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv); setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
  sb in = {0};
  for (;;) {
    char *hend; while (!(in.s && (hend = strstr(in.s, "\r\n\r\n")))) {
      char buf[65536]; ssize_t r = recv(fd, buf, sizeof buf, 0); if (r <= 0 || in.n > (1 << 20)) goto done; sb_put(&in, buf, r);
    }
    size_t hlen = hend - in.s + 4; char method[8] = {0}, path[256] = {0}; sscanf(in.s, "%7s %255s", method, path);
    size_t clen = 0; int keep = 1, deny = 0; const char *ver = strstr(in.s, "HTTP/1.0"); if (ver && ver < hend) keep = 0;
    for (char *l = strstr(in.s, "\r\n"); l && l < hend; l = strstr(l + 2, "\r\n")) {
      if (!strncasecmp(l + 2, "Content-Length:", 15)) clen = strtoul(l + 17, NULL, 10);
      else if (!strncasecmp(l + 2, "Origin:", 7)) { const char *v = l + 9; while (*v == ' ') v++; deny |= !origin_ok(v); }
      else if (!strncasecmp(l + 2, "Host:", 5)) { const char *v = l + 7; while (*v == ' ') v++; deny |= !host_ok(v); }
      else if (!strncasecmp(l + 2, "Connection:", 11)) { const char *v = l + 13; while (*v == ' ') v++; if (!strncasecmp(v, "close", 5)) keep = 0; else if (!strncasecmp(v, "keep-alive", 10)) keep = 1; }
    }
    sb out = {0}; int code = 200;
    if (deny) { code = 403; err_body(&out, "web pages may not use this server (EGEMMA_CORS, EGEMMA_HOSTS)"); respond(fd, code, &out, 0); free(out.s); goto done; }
    if (clen > (64u << 20)) { code = 413; err_body(&out, "body too large"); respond(fd, code, &out, 0); free(out.s); goto done; }
    while (in.n < hlen + clen) { char buf[65536]; ssize_t r = recv(fd, buf, sizeof buf, 0); if (r <= 0) { free(out.s); goto done; } sb_put(&in, buf, r); }
    const char *body = in.s + hlen;
    if (!strcmp(method, "GET") && (!strcmp(path, "/health") || !strcmp(path, "/v1/health"))) {
      pthread_mutex_lock(&MU); sb_printf(&out, "{\"status\":\"ok\",\"model\":\"%s\",\"cap\":%d,\"dim\":%d,\"requests\":%ld,\"inputs\":%ld,\"truncated\":%ld,\"backend\":\"libnpu_g6 DGC0\",\"buckets\":{", MODEL_ID, CAP, DIM, ST_REQ, ST_INP, ST_TRUNC);
      for (int i = 0; i < NBK; ++i) sb_printf(&out, "%s\"%d\":%ld", i ? "," : "", BK[i].cap, BK[i].used); sb_put(&out, "}}", 2); pthread_mutex_unlock(&MU);
    } else if (!strcmp(method, "GET") && (!strcmp(path, "/models") || !strcmp(path, "/v1/models"))) {
      sb_printf(&out, "{\"object\":\"list\",\"data\":[{\"id\":\"%s\",\"object\":\"model\",\"owned_by\":\"local\"}]}", MODEL_ID);
    } else if (!strcmp(method, "POST") && (!strcmp(path, "/embeddings") || !strcmp(path, "/v1/embeddings"))) {
      handle_embeddings(body, clen, &out, &code);
    } else { code = 404; err_body(&out, "not found"); }
    int bad = respond(fd, code, &out, keep); free(out.s);
    size_t used = hlen + clen; memmove(in.s, in.s + used, in.n - used); in.n -= used; in.s[in.n] = 0;
    if (bad || !keep) break;
  }
done:
  free(in.s); close(fd); return NULL;
}

int main(int argc, char **argv) {
  if (argc < 5) { fprintf(stderr, "usage: %s <sentencepiece.model> <port> <host> <split dir> [split dir ...]\n", argv[0]); return 1; }
  int idle = getenv("EGEMMA_IDLE_EXIT") ? atoi(getenv("EGEMMA_IDLE_EXIT")) : 0;
  // service mode: root child of a user-owned supervisor shell, exit with it. On-demand mode: started detached by a client
  // (g6rag), lives until idle.
  if (!idle) prctl(PR_SET_PDEATHSIG, SIGTERM);
  int port = atoi(argv[2]); const char *host = argv[3]; if (getenv("EGEMMA_MODEL_ID")) MODEL_ID = getenv("EGEMMA_MODEL_ID");
  // bind before loading the model: a second on-demand start fails here at once instead of loading the NPU program twice,
  // and clients that connect during the ~0.5 s load wait in the listen backlog
  int s = socket(AF_INET, SOCK_STREAM, 0), one = 1; setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
  struct sockaddr_in ad = {0}; ad.sin_family = AF_INET; ad.sin_port = htons(port);
  if (!strcmp(host, "localhost")) host = "127.0.0.1";
  if (inet_pton(AF_INET, host, &ad.sin_addr) != 1) { fprintf(stderr, "%s is not an IPv4 address\n", host); return 1; }   // unchecked, it meant 0.0.0.0: every network
  if (bind(s, (struct sockaddr *)&ad, sizeof ad) || listen(s, 64)) { perror("bind/listen"); return 8; }
  setenv("G6_NOLOCK", "1", 1);
  SP = spm_load(argv[1]); if (!SP) return 2;
  DEV = g6_open(6); if (!DEV) return 3;
  for (int i = 4; i < argc && NBK < 8; ++i) {
    double a = g6_now_ms(); g6_prog *p = g6_load(DEV, argv[i]); if (!p) return 4; bucket b = {0}; b.g = g6_bind(DEV, p, NULL); if (!b.g) return 5;
    size_t ni = g6_in_size(b.g, 0), no = g6_out_size(b.g, 0); b.cap = (int)(ni / 4);
    if (DIM && (int)(no / 4) != DIM) { fprintf(stderr, "%s: output dim %zu differs\n", argv[i], no / 4); return 6; } DIM = (int)(no / 4);
    b.in = g6_alloc(DEV, ni); b.out = g6_alloc(DEV, no); if (!b.in || !b.out) return 6;
    int k = NBK++; while (k && BK[k - 1].cap > b.cap) { BK[k] = BK[k - 1]; --k; } BK[k] = b;     // sorted by cap
    fprintf(stderr, "[egemma] bucket seq%d loaded in %.0f ms (%s)\n", b.cap, g6_now_ms() - a, argv[i]);
  }
  CAP = BK[NBK - 1].cap;
  float *v = malloc(sizeof(float) * DIM); int nt;
  for (int i = 0; i < NBK; ++i) {                              // warm every bucket once (input sized to land in it)
    int want = BK[i].cap - 32; char *w = malloc(want * 2 + 1); for (int k = 0; k < want; ++k) { w[2 * k] = 'a'; w[2 * k + 1] = ' '; } w[want * 2] = 0;
    if (i == 0) { w[2] = 0; }
    double a = g6_now_ms(); if (embed_one(w, strlen(w), "document", v, &nt)) { fprintf(stderr, "warm-up failed\n"); return 7; } free(w);
    fprintf(stderr, "[egemma] warm-up %d tokens: %.1f ms\n", nt, g6_now_ms() - a);
  }
  free(v); for (int i = 0; i < NBK; ++i) BK[i].used = 0; ST_INP = ST_TRUNC = 0; g6_wake(DEV, 0);
  printf("[egemma] %s cap=%d dim=%d buckets=%d on http://%s:%d/v1 (libnpu_g6, DGC0 direct)%s\n", MODEL_ID, CAP, DIM, NBK, host, port,
         idle ? " on demand" : ""); fflush(stdout);
  LAST_MS = g6_now_ms();
  for (;;) {
    if (idle) {
      struct pollfd pf = { s, POLLIN, 0 };
      if (poll(&pf, 1, 1000) <= 0) {
        if (!__atomic_load_n(&ACTIVE, __ATOMIC_SEQ_CST) && g6_now_ms() - LAST_MS > idle * 1000.0) {
          printf("[egemma] idle %d s, exiting\n", idle); fflush(stdout); return 0;
        }
        continue;
      }
    }
    int c = accept(s, NULL, NULL); if (c < 0) { if (errno == EINTR) continue; perror("accept"); continue; }
    pthread_t th; if (pthread_create(&th, NULL, conn_thread, (void *)(intptr_t)c)) { close(c); continue; } pthread_detach(th);
  }
}
