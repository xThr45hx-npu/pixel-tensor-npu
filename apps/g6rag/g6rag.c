// g6rag — fleet text RAG in C: markdown/text corpus → section chunks → EmbeddingGemma vectors from the local NPU
// embedding server (egemma_server, default http://127.0.0.1:8101) → flat index file → cosine top-k. Also an MCP server
// (stdio JSON-RPC) exposing search_knowledge / reindex to agents. No root needed (the server owns the NPU).
//   g6rag index <index.g6rag> [root ...]              incremental: unchanged files (path, mtime, size) keep their vectors
//   g6rag query <index.g6rag> "<query>" [top_k] [max_chars]
//   g6rag mcp   <index.g6rag> [root ...]               MCP over stdio; a search refreshes the index if the last refresh is >5 min old
// No roots on the command line → ~/agents/rag/g6rag.roots (one place, so every instance indexes the same corpus).
// Roots: see scan() (plain = recursive, flat:, fallback:); *.md (and *.txt with G6RAG_TXT=1); exclude list + content dedupe. Env: G6RAG_URL_PORT (8101), G6RAG_SPM (tokenizer model,
// for chunk sizing), G6RAG_MAX_TOKENS (chunk size, default 1000 → seq1024 bucket with the prefix; best of 256/512/1000/1900 on a 10-query check; up to 2038 uses seq2048).
#include "json.h"
#include "spm_bpe.h"
#include <arpa/inet.h>
#include <dirent.h>
#include <math.h>
#include <netinet/in.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define DIM 768
static int PORT = 8101, MAXTOK = 1000;
static spm *SP;

// ------------------------------------------------------------------ small helpers
typedef struct { char *s; size_t n, cap; } buf;
static void bput(buf *b, const char *s, size_t n) { json_put(&b->s, &b->n, &b->cap, s, n); }
static void bputs(buf *b, const char *s) { bput(b, s, strlen(s)); }
static void bprintf(buf *b, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
#include <stdarg.h>
static void bprintf(buf *b, const char *fmt, ...) {
  va_list ap; va_start(ap, fmt); int n = vsnprintf(NULL, 0, fmt, ap); va_end(ap);
  char *t = malloc(n + 1); va_start(ap, fmt); vsnprintf(t, n + 1, fmt, ap); va_end(ap); bput(b, t, n); free(t);
}
static char *read_all(const char *path, size_t *n) {
  FILE *f = fopen(path, "rb"); if (!f) return NULL; fseek(f, 0, SEEK_END); long l = ftell(f); fseek(f, 0, SEEK_SET);
  char *d = malloc(l + 1); if (fread(d, 1, l, f) != (size_t)l) { fclose(f); free(d); return NULL; } fclose(f); d[l] = 0; *n = l; return d;
}
static int ntok(const char *s, size_t n) { static int32_t *ids; static int cap; if (cap < (int)n + 8) { cap = (int)n + 8; ids = realloc(ids, sizeof(int32_t) * cap); } return spm_encode(SP, s, (int)n, ids, cap); }

// ------------------------------------------------------------------ embedding server client
// The embedding server runs on demand (2026-11-02): G6RAG_AUTOSTART = launcher path ("" disables); default
// embeddinggemma-ondemand next to this binary, else ~/agents/build/embeddinggemma-ondemand. At most one start per 10 s
// (the MCP server is long-lived and outlives each idle-exited embedder).
static void autostart_embedder(void) {
  static time_t last; time_t now = time(NULL); if (last && now - last < 10) return; last = now;
  const char *e = getenv("G6RAG_AUTOSTART"); char p[4096];
  if (e) { if (!*e) return; snprintf(p, sizeof p, "%s", e); }
  else {
    char exe[4000]; ssize_t n = readlink("/proc/self/exe", exe, sizeof exe - 1); p[0] = 0;
    if (n > 0) { exe[n] = 0; char *sl = strrchr(exe, '/'); if (sl) { *sl = 0; snprintf(p, sizeof p, "%s/embeddinggemma-ondemand", exe); } }
    if (!p[0] || access(p, X_OK)) snprintf(p, sizeof p, "/data/data/com.termux/files/home/agents/build/embeddinggemma-ondemand");
  }
  if (access(p, X_OK)) return;
  char cmd[4200]; snprintf(cmd, sizeof cmd, "'%s' %d >/dev/null 2>&1", p, PORT);
  if (system(cmd)) {}
}
static int embed(char **texts, size_t *lens, int n, const char *type, float *out) {   // out [n][DIM], L2-normalized by server
  buf body = {0}; bputs(&body, "{\"input\":[");
  for (int i = 0; i < n; ++i) { if (i) bputs(&body, ","); json_put_str(&body.s, &body.n, &body.cap, texts[i], lens[i]); }
  bprintf(&body, "],\"input_type\":\"%s\"}", type);
  int fd = socket(AF_INET, SOCK_STREAM, 0); struct sockaddr_in a = {0}; a.sin_family = AF_INET; a.sin_port = htons(PORT); inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
  if (connect(fd, (struct sockaddr *)&a, sizeof a)) {   // not running: start it on demand (embeddinggemma-ondemand), retry ~6 s
    close(fd); fd = -1; autostart_embedder();
    for (int t = 0; t < 120 && fd < 0; ++t) {
      usleep(50000); fd = socket(AF_INET, SOCK_STREAM, 0);
      if (connect(fd, (struct sockaddr *)&a, sizeof a)) { close(fd); fd = -1; }
    }
    if (fd < 0) { fprintf(stderr, "g6rag: embedding server :%d not reachable (autostart failed)\n", PORT); free(body.s); return -1; }
  }
  buf req = {0}; bprintf(&req, "POST /v1/embeddings HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n", body.n);
  bput(&req, body.s, body.n); free(body.s);
  for (size_t o = 0; o < req.n;) { ssize_t w = send(fd, req.s + o, req.n - o, MSG_NOSIGNAL); if (w <= 0) { close(fd); free(req.s); return -1; } o += w; }
  free(req.s); buf resp = {0}; char tmp[65536]; ssize_t r; while ((r = recv(fd, tmp, sizeof tmp, 0)) > 0) bput(&resp, tmp, r); close(fd);
  char *hb = resp.s ? strstr(resp.s, "\r\n\r\n") : NULL; if (!hb) { free(resp.s); return -1; }
  jval *j = json_parse(hb + 4, resp.n - (hb + 4 - resp.s)); jval *d = json_get(j, "data"); int ok = d && d->n == n;
  for (int i = 0; ok && i < n; ++i) { jval *e = json_get(json_at(d, i), "embedding"); if (!e || e->n != DIM) { ok = 0; break; } for (int k = 0; k < DIM; ++k) out[(size_t)i * DIM + k] = (float)json_num(e->items[k], 0); }
  if (!ok) fprintf(stderr, "g6rag: bad embedding response: %.200s\n", hb + 4);
  json_free(j); free(resp.s); return ok ? 0 : -1;
}

// ------------------------------------------------------------------ index
typedef struct { char *path; int64_t mtime, size; } rfile;
typedef struct { int file, l0, l1, ntok; char *text; size_t len; } rchunk;
typedef struct { rfile *f; int nf; rchunk *c; int nc; float *v; } ragidx;
static void idx_free(ragidx *x) { for (int i = 0; i < x->nf; ++i) free(x->f[i].path); for (int i = 0; i < x->nc; ++i) free(x->c[i].text); free(x->f); free(x->c); free(x->v); memset(x, 0, sizeof *x); }
static int idx_load(const char *path, ragidx *x) {
  memset(x, 0, sizeof *x); FILE *f = fopen(path, "rb"); if (!f) return -1; char mg[8]; uint32_t h[3];
  if (fread(mg, 1, 8, f) != 8 || memcmp(mg, "G6RAG1\0\0", 8) || fread(h, 4, 3, f) != 3 || h[0] != DIM) { fclose(f); return -1; }
  fseek(f, 0, SEEK_END); const long fsz = ftell(f); fseek(f, 20, SEEK_SET);   // no count or length in the file can be larger than the file
  if (fsz < 20 || h[1] > (size_t)fsz / 20 || h[2] > (size_t)fsz / (sizeof(float) * DIM)) { fclose(f); return -1; }
  x->nf = h[1]; x->nc = h[2]; x->f = calloc(x->nf + 1, sizeof(rfile)); x->c = calloc(x->nc + 1, sizeof(rchunk)); x->v = malloc(sizeof(float) * DIM * (x->nc + 1)); if (!x->f || !x->c || !x->v) goto bad;
  for (int i = 0; i < x->nf; ++i) { uint32_t l; if (fread(&l, 4, 1, f) != 1 || l > fsz) goto bad; x->f[i].path = calloc((size_t)l + 1, 1); if (!x->f[i].path || fread(x->f[i].path, 1, l, f) != l || fread(&x->f[i].mtime, 8, 1, f) != 1 || fread(&x->f[i].size, 8, 1, f) != 1) goto bad; }
  for (int i = 0; i < x->nc; ++i) { uint32_t m[5]; if (fread(m, 4, 5, f) != 5 || m[0] >= (uint32_t)x->nf || m[4] > fsz) goto bad; rchunk *c = &x->c[i]; c->file = m[0]; c->l0 = m[1]; c->l1 = m[2]; c->ntok = m[3]; c->len = m[4]; c->text = malloc(c->len + 1); if (!c->text || fread(c->text, 1, c->len, f) != c->len) goto bad; c->text[c->len] = 0; }
  if (fread(x->v, sizeof(float) * DIM, x->nc, f) != (size_t)x->nc) goto bad; fclose(f); return 0;
bad:
  fclose(f); idx_free(x); return -1;
}
static int idx_save(const char *path, const ragidx *x) {
  char tmp[4096]; snprintf(tmp, sizeof tmp, "%s.tmp.%d", path, (int)getpid()); FILE *f = fopen(tmp, "wb"); if (!f) { perror(tmp); return -1; }   // per-process tmp: several MCP instances may reindex at once
  uint32_t h[3] = {DIM, (uint32_t)x->nf, (uint32_t)x->nc}; fwrite("G6RAG1\0\0", 1, 8, f); fwrite(h, 4, 3, f);
  for (int i = 0; i < x->nf; ++i) { uint32_t l = strlen(x->f[i].path); fwrite(&l, 4, 1, f); fwrite(x->f[i].path, 1, l, f); fwrite(&x->f[i].mtime, 8, 1, f); fwrite(&x->f[i].size, 8, 1, f); }
  for (int i = 0; i < x->nc; ++i) { const rchunk *c = &x->c[i]; uint32_t m[5] = {(uint32_t)c->file, (uint32_t)c->l0, (uint32_t)c->l1, (uint32_t)c->ntok, (uint32_t)c->len}; fwrite(m, 4, 5, f); fwrite(c->text, 1, c->len, f); }
  fwrite(x->v, sizeof(float) * DIM, x->nc, f); fclose(f); return rename(tmp, path);
}
// corpus scan. Root forms: "<dir>" recursive; "flat:<dir>" top level only; "fallback:<dir>" recursive but a file whose
// basename was already indexed is skipped (snapshot dirs). Every file: skipped if its content equals an indexed file's
// (copies of the house rules etc.) or its path contains a line of the exclude file (G6RAG_EXCLUDE, default
// ~/agents/rag/g6rag.exclude; '#' comments).
typedef struct { char **p; int n, cap; } plist;
static void padd(plist *l, char *s) { if (l->n == l->cap) { l->cap = l->cap ? l->cap * 2 : 64; l->p = realloc(l->p, sizeof(char *) * l->cap); } l->p[l->n++] = s; }
static plist EXCL;
static void load_excl(void) {
  const char *f = getenv("G6RAG_EXCLUDE") ? getenv("G6RAG_EXCLUDE") : "/data/data/com.termux/files/home/agents/rag/g6rag.exclude";
  FILE *fp = fopen(f, "r"); if (!fp) return; char ln[1024];
  while (fgets(ln, sizeof ln, fp)) { ln[strcspn(ln, "\r\n")] = 0; char *t = ln; while (*t == ' ') t++; if (*t && *t != '#') padd(&EXCL, strdup(t)); }
  fclose(fp);
}
static int excluded(const char *path) { for (int i = 0; i < EXCL.n; ++i) if (strstr(path, EXCL.p[i])) return 1; return 0; }
static uint64_t fhash(const char *path) {
  size_t n; char *d = read_all(path, &n); if (!d) return 0; uint64_t h = 1469598103934665603ull; for (size_t i = 0; i < n; ++i) { h ^= (uint8_t)d[i]; h *= 1099511628211ull; } free(d); return h ^ n;
}
typedef struct { plist base; uint64_t *hash; int nh, ch; } seenset;
static void scan(const char *dir, int recursive, int fallback, plist *out, seenset *seen) {
  DIR *d = opendir(dir); if (!d) return; struct dirent *e; plist here = {0}, sub = {0};
  while ((e = readdir(d))) {
    if (e->d_name[0] == '.') continue; char p[4096]; snprintf(p, sizeof p, "%s/%s", dir, e->d_name); struct stat st; if (stat(p, &st)) continue;
    if (S_ISDIR(st.st_mode)) { if (recursive) padd(&sub, strdup(p)); continue; }
    size_t l = strlen(e->d_name); if (!(l > 3 && (!strcmp(e->d_name + l - 3, ".md") || (getenv("G6RAG_TXT") && !strcmp(e->d_name + l - 4, ".txt"))))) continue;
    if (excluded(p)) continue;
    padd(&here, strdup(p));
  }
  closedir(d);
  for (int i = 0; i < here.n; ++i) {
    const char *b = strrchr(here.p[i], '/') + 1; int skip = 0;
    if (fallback) for (int k = 0; k < seen->base.n; ++k) if (!strcmp(seen->base.p[k], b)) { skip = 1; break; }
    uint64_t h = skip ? 0 : fhash(here.p[i]); if (!skip) for (int k = 0; k < seen->nh; ++k) if (seen->hash[k] == h) { skip = 1; break; }
    if (skip) { free(here.p[i]); continue; }
    padd(out, here.p[i]); padd(&seen->base, strdup(b));
    if (seen->nh == seen->ch) { seen->ch = seen->ch ? seen->ch * 2 : 64; seen->hash = realloc(seen->hash, sizeof(uint64_t) * seen->ch); } seen->hash[seen->nh++] = h;
  }
  for (int i = 0; i < sub.n; ++i) { scan(sub.p[i], recursive, fallback, out, seen); free(sub.p[i]); }
  free(here.p); free(sub.p);
}
// section chunker: breaks at markdown headings, merges small sections up to MAXTOK, splits big ones at blank lines/lines
typedef struct { int l0, l1; size_t o0, o1; } span;
static int chunk_file(const char *text, size_t n, span **out) {
  int nl = 1; for (size_t i = 0; i < n; ++i) nl += text[i] == '\n';
  size_t *lo = malloc(sizeof(size_t) * (nl + 1)); int k = 0; lo[k++] = 0; for (size_t i = 0; i < n; ++i) if (text[i] == '\n') lo[k++] = i + 1; lo[k] = n; nl = k;
  // sections: start at line 0 and at every heading line
  int *sec = malloc(sizeof(int) * (nl + 1)); int ns = 0; sec[ns++] = 0;
  for (int i = 1; i < nl; ++i) if (text[lo[i]] == '#') sec[ns++] = i; sec[ns] = nl;
  span *sp = NULL; int nsp = 0, cap = 0; int cur0 = -1, cur1 = -1; int curtok = 0;
  #define EMIT(a, b) do { if ((a) >= 0 && (b) > (a)) { if (nsp == cap) { cap = cap ? cap * 2 : 16; sp = realloc(sp, sizeof(span) * cap); } sp[nsp++] = (span){(a), (b), lo[(a)], lo[(b)]}; } } while (0)
  for (int s = 0; s < ns; ++s) {
    int a = sec[s], b = sec[s + 1]; int t = ntok(text + lo[a], lo[b] - lo[a]);
    if (t > MAXTOK) {                                   // big section: flush current, split by line groups
      EMIT(cur0, cur1); cur0 = -1; curtok = 0; int g0 = a, gt = 0;
      for (int i = a; i < b; ++i) {
        int lt = ntok(text + lo[i], lo[i + 1] - lo[i]);
        if (gt + lt > MAXTOK && i > g0) { EMIT(g0, i); g0 = i; gt = 0; }
        if (lt > MAXTOK) { EMIT(g0, i); EMIT(i, i + 1); g0 = i + 1; gt = 0; continue; }   // single huge line: own chunk (server truncates)
        gt += lt;
      }
      EMIT(g0, b); continue;
    }
    if (cur0 >= 0 && curtok + t > MAXTOK) { EMIT(cur0, cur1); cur0 = -1; curtok = 0; }
    if (cur0 < 0) cur0 = a; cur1 = b; curtok += t;
  }
  EMIT(cur0, cur1);
  #undef EMIT
  free(lo); free(sec); *out = sp; return nsp;
}
static int do_index(const char *ipath, char **roots, int nroots, int verbose) {
  ragidx old, nw = {0}; int have_old = idx_load(ipath, &old) == 0; plist files = {0}; seenset seen = {0};
  if (!EXCL.n) load_excl();
  for (int r = 0; r < nroots; ++r) {
    const char *rt = roots[r]; int rec = 1, fb = 0;
    if (!strncmp(rt, "flat:", 5)) { rec = 0; rt += 5; } else if (!strncmp(rt, "fallback:", 9)) { fb = 1; rt += 9; }
    scan(rt, rec, fb, &files, &seen);
  }
  int reused = 0, embedded = 0; double t0 = (double)clock() / CLOCKS_PER_SEC; time_t w0 = time(NULL); (void)t0;
  nw.f = calloc(files.n + 1, sizeof(rfile)); int ccap = 64; nw.c = calloc(ccap, sizeof(rchunk)); nw.v = malloc(sizeof(float) * DIM * ccap);
  for (int fi = 0; fi < files.n; ++fi) {
    struct stat st; if (stat(files.p[fi], &st)) continue; rfile rf = {strdup(files.p[fi]), (int64_t)st.st_mtime, (int64_t)st.st_size}; int my = nw.nf; nw.f[nw.nf++] = rf;
    int of = -1; if (have_old) for (int i = 0; i < old.nf; ++i) if (!strcmp(old.f[i].path, rf.path) && old.f[i].mtime == rf.mtime && old.f[i].size == rf.size) { of = i; break; }
    if (of >= 0) {                                      // unchanged: copy chunks + vectors
      for (int i = 0; i < old.nc; ++i) if (old.c[i].file == of) {
        if (nw.nc == ccap) { ccap *= 2; nw.c = realloc(nw.c, sizeof(rchunk) * ccap); nw.v = realloc(nw.v, sizeof(float) * DIM * ccap); }
        nw.c[nw.nc] = old.c[i]; nw.c[nw.nc].file = my; nw.c[nw.nc].text = malloc(old.c[i].len + 1); memcpy(nw.c[nw.nc].text, old.c[i].text, old.c[i].len + 1);
        memcpy(nw.v + (size_t)nw.nc * DIM, old.v + (size_t)i * DIM, sizeof(float) * DIM); nw.nc++; reused++;
      }
      continue;
    }
    size_t n; char *text = read_all(rf.path, &n); if (!text) continue; span *sp; int nsp = chunk_file(text, n, &sp);
    for (int b = 0; b < nsp; b += 4) {                  // embed in small batches
      int m = nsp - b < 4 ? nsp - b : 4; char *tx[4]; size_t tl[4];
      for (int i = 0; i < m; ++i) { tx[i] = text + sp[b + i].o0; tl[i] = sp[b + i].o1 - sp[b + i].o0; }
      while (nw.nc + m > ccap) { ccap *= 2; nw.c = realloc(nw.c, sizeof(rchunk) * ccap); nw.v = realloc(nw.v, sizeof(float) * DIM * ccap); }
      if (embed(tx, tl, m, "document", nw.v + (size_t)nw.nc * DIM)) { free(sp); free(text); return -1; }
      for (int i = 0; i < m; ++i) { rchunk *c = &nw.c[nw.nc++]; c->file = my; c->l0 = sp[b + i].l0 + 1; c->l1 = sp[b + i].l1; c->len = tl[i]; c->text = malloc(tl[i] + 1); memcpy(c->text, tx[i], tl[i]); c->text[tl[i]] = 0; c->ntok = ntok(tx[i], tl[i]); embedded++; }
    }
    if (verbose) fprintf(stderr, "  %s: %d chunks\n", rf.path, nsp);
    free(sp); free(text);
  }
  int r = idx_save(ipath, &nw);
  fprintf(stderr, "g6rag: %d files, %d chunks (%d reused, %d embedded) in %ld s -> %s\n", nw.nf, nw.nc, reused, embedded, (long)(time(NULL) - w0), ipath);
  if (have_old) idx_free(&old); idx_free(&nw); for (int i = 0; i < files.n; ++i) free(files.p[i]); for (int i = 0; i < seen.base.n; ++i) free(seen.base.p[i]); free(files.p); free(seen.base.p); free(seen.hash);
  return r;
}
static int do_query(const char *ipath, const char *q, int k, int maxc, buf *out) {
  ragidx x; if (idx_load(ipath, &x)) { bprintf(out, "g6rag: no index at %s (run reindex)\n", ipath); return -1; }
  float qv[DIM]; char *t[1] = {(char *)q}; size_t l[1] = {strlen(q)};
  if (embed(t, l, 1, "query", qv)) { bputs(out, "g6rag: embedding server not reachable\n"); idx_free(&x); return -1; }
  int *top = malloc(sizeof(int) * (k + 1)); float *ts = malloc(sizeof(float) * (k + 1)); int nt = 0;
  for (int i = 0; i < x.nc; ++i) {
    float s = 0; const float *v = x.v + (size_t)i * DIM; for (int d = 0; d < DIM; ++d) s += v[d] * qv[d];
    int p = nt < k ? nt++ : k; if (p == k && s <= ts[k - 1]) continue; if (p == k) p = k - 1;
    while (p > 0 && ts[p - 1] < s) { ts[p] = ts[p - 1]; top[p] = top[p - 1]; --p; } ts[p] = s; top[p] = i;
  }
  for (int r = 0; r < nt; ++r) {
    rchunk *c = &x.c[top[r]]; size_t n = c->len < (size_t)maxc ? c->len : (size_t)maxc;
    bprintf(out, "[%d] score %.3f  %s:%d-%d  (%d tokens)\n", r + 1, ts[r], x.f[c->file].path, c->l0, c->l1, c->ntok);
    bput(out, c->text, n); if (n < c->len) bputs(out, "\n…(truncated)"); bputs(out, "\n\n");
  }
  if (!nt) bputs(out, "no results\n");
  free(top); free(ts); idx_free(&x); return 0;
}

// ------------------------------------------------------------------ MCP (stdio, newline-delimited JSON-RPC 2.0)
static void mcp_send(buf *b) { bputs(b, "\n"); fwrite(b->s, 1, b->n, stdout); fflush(stdout); free(b->s); }
static void mcp_result(const jval *id, const char *result_json) {
  buf b = {0}; bputs(&b, "{\"jsonrpc\":\"2.0\",\"id\":"); if (id) bput(&b, id->raw, id->rawlen); else bputs(&b, "null"); bprintf(&b, ",\"result\":%s}", result_json); mcp_send(&b);
}
static void mcp_text(const jval *id, const char *text, size_t n, int is_err) {
  buf r = {0}; bputs(&r, "{\"content\":[{\"type\":\"text\",\"text\":"); json_put_str(&r.s, &r.n, &r.cap, text, n); bprintf(&r, "}],\"isError\":%s}", is_err ? "true" : "false");
  mcp_result(id, r.s); free(r.s);
}
static int do_mcp(const char *ipath, char **roots, int nroots) {
  char *line = NULL; size_t cap = 0;                 // (no reindex at start: the first search refreshes, so the handshake stays fast)
  while (getline(&line, &cap, stdin) > 0) {          // a message is one line, however long
    jval *m = json_parse(line, strcspn(line, "\r\n")); if (!m) continue;
    const char *method = json_str(json_get(m, "method"), ""); jval *id = json_get(m, "id"), *params = json_get(m, "params");
    if (!strcmp(method, "initialize")) {
      const char *pv = json_str(json_get(params, "protocolVersion"), "2025-06-18"); buf r = {0};
      bputs(&r, "{\"protocolVersion\":"); json_put_str(&r.s, &r.n, &r.cap, pv, strlen(pv));
      bputs(&r, ",\"capabilities\":{\"tools\":{}},\"serverInfo\":{\"name\":\"g6rag\",\"version\":\"1.0\"},\"instructions\":\"Fleet knowledge base (all agents' memories, agent notes, house rules, model guides, build docs) embedded with EmbeddingGemma-300M on the Tensor G6 NPU. Use search_knowledge before relying on memory for fleet facts.\"}");
      mcp_result(id, r.s); free(r.s);
    } else if (!strcmp(method, "tools/list")) {
      mcp_result(id, "{\"tools\":[{\"name\":\"search_knowledge\",\"description\":\"Semantic search over the fleet knowledge base: every agent's memories (Claude, grok, agy reports) plus fleet notes (house rules, delegation playbook, model guides, local models, compiler and NPU notes), embedded with EmbeddingGemma on the G6 NPU. Returns the best-matching sections with file path and line range.\",\"inputSchema\":{\"type\":\"object\",\"properties\":{\"query\":{\"type\":\"string\",\"description\":\"natural-language question or keywords\"},\"top_k\":{\"type\":\"integer\",\"description\":\"number of sections (default 3)\"},\"max_chars\":{\"type\":\"integer\",\"description\":\"max characters per section (default 4000)\"}},\"required\":[\"query\"]}},"
                     "{\"name\":\"reindex\",\"description\":\"Re-scan the corpus and embed new or changed files (unchanged files are reused).\",\"inputSchema\":{\"type\":\"object\",\"properties\":{}}}]}");
    } else if (!strcmp(method, "tools/call")) {
      const char *name = json_str(json_get(params, "name"), ""); jval *args = json_get(params, "arguments");
      if (!strcmp(name, "search_knowledge")) {
        static time_t last; if (time(NULL) - last > 300) { do_index(ipath, roots, nroots, 0); last = time(NULL); }   // pick up edited memories/notes
        const char *q = json_str(json_get(args, "query"), ""); int k = (int)json_num(json_get(args, "top_k"), 3), mc = (int)json_num(json_get(args, "max_chars"), 4000);
        if (k < 1) k = 1; if (k > 20) k = 20; if (mc < 200) mc = 200; buf out = {0};
        int r = *q ? do_query(ipath, q, k, mc, &out) : (bputs(&out, "query is empty"), -1); mcp_text(id, out.s ? out.s : "", out.n, r != 0); free(out.s);
      } else if (!strcmp(name, "reindex")) {
        int r = do_index(ipath, roots, nroots, 0); const char *msg = r ? "reindex failed (is the embedding server on :8101 up?)" : "reindex done"; mcp_text(id, msg, strlen(msg), r != 0);
      } else { buf b = {0}; bputs(&b, "{\"jsonrpc\":\"2.0\",\"id\":"); if (id) bput(&b, id->raw, id->rawlen); else bputs(&b, "null"); bputs(&b, ",\"error\":{\"code\":-32602,\"message\":\"unknown tool\"}}"); mcp_send(&b); }
    } else if (!strcmp(method, "ping")) mcp_result(id, "{}");
    else if (id && strncmp(method, "notifications/", 14)) { buf b = {0}; bputs(&b, "{\"jsonrpc\":\"2.0\",\"id\":"); bput(&b, id->raw, id->rawlen); bputs(&b, ",\"error\":{\"code\":-32601,\"message\":\"method not found\"}}"); mcp_send(&b); }
    json_free(m);
  }
  return 0;
}

// corpus roots: command line, else one per line from G6RAG_ROOTS (default ~/agents/rag/g6rag.roots; '#' comments, ~ = $HOME)
static int load_roots(char ***out) {
  const char *f = getenv("G6RAG_ROOTS") ? getenv("G6RAG_ROOTS") : "/data/data/com.termux/files/home/agents/rag/g6rag.roots";
  FILE *fp = fopen(f, "r"); if (!fp) { fprintf(stderr, "g6rag: no roots given and %s missing\n", f); return 0; }
  char ln[4096]; int n = 0; char **r = NULL; const char *home = getenv("HOME") ? getenv("HOME") : "/data/data/com.termux/files/home";
  while (fgets(ln, sizeof ln, fp)) {
    ln[strcspn(ln, "\r\n")] = 0; char *t = ln; while (*t == ' ') t++; if (!*t || *t == '#') continue;
    char full[4096]; const char *pre = ""; if (!strncmp(t, "flat:", 5)) { pre = "flat:"; t += 5; } else if (!strncmp(t, "fallback:", 9)) { pre = "fallback:"; t += 9; }
    if (t[0] == '~') snprintf(full, sizeof full, "%s%s%s", pre, home, t + 1); else snprintf(full, sizeof full, "%s%s", pre, t);
    r = realloc(r, sizeof(char *) * (n + 1)); r[n++] = strdup(full);
  }
  fclose(fp); *out = r; return n;
}
int main(int argc, char **argv) {
  if (argc < 3) { fprintf(stderr, "usage: g6rag index|query|mcp <index> ...\n"); return 1; }
  if (getenv("G6RAG_URL_PORT")) PORT = atoi(getenv("G6RAG_URL_PORT")); if (getenv("G6RAG_MAX_TOKENS")) MAXTOK = atoi(getenv("G6RAG_MAX_TOKENS"));
  const char *spmp = getenv("G6RAG_SPM") ? getenv("G6RAG_SPM") : "/data/data/com.termux/files/home/agents/G6_NPU_Models/sentencepiece.model";
  if (!strcmp(argv[1], "query")) {
    if (argc < 4) return 1; buf out = {0}; int r = do_query(argv[2], argv[3], argc > 4 ? atoi(argv[4]) : 3, argc > 5 ? atoi(argv[5]) : 4000, &out);
    fwrite(out.s ? out.s : "", 1, out.n, stdout); free(out.s); return r ? 2 : 0;
  }
  SP = spm_load(spmp); if (!SP) return 3;
  char **roots = argv + 3; int nroots = argc - 3; if (nroots <= 0) nroots = load_roots(&roots); if (nroots <= 0) return 1;
  if (!strcmp(argv[1], "index")) return do_index(argv[2], roots, nroots, 1) ? 2 : 0;
  if (!strcmp(argv[1], "mcp")) return do_mcp(argv[2], roots, nroots);
  return 1;
}
