// json.c — see json.h.
#include "json.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef struct { const char *p, *e; int depth; } jp;
static void ws(jp *j) { while (j->p < j->e && (*j->p == ' ' || *j->p == '\n' || *j->p == '\r' || *j->p == '\t')) j->p++; }
void json_put(char **b, size_t *n, size_t *cap, const char *s, size_t len) {
  if (*n + len + 1 > *cap) { *cap = (*n + len + 1) * 2; *b = realloc(*b, *cap); }
  memcpy(*b + *n, s, len); *n += len; (*b)[*n] = 0;
}
static void put_utf8(char **b, size_t *n, size_t *cap, unsigned cp) {
  char u[4]; int k;
  if (cp < 0x80) { u[0] = (char)cp; k = 1; }
  else if (cp < 0x800) { u[0] = (char)(0xC0 | cp >> 6); u[1] = (char)(0x80 | (cp & 63)); k = 2; }
  else if (cp < 0x10000) { u[0] = (char)(0xE0 | cp >> 12); u[1] = (char)(0x80 | ((cp >> 6) & 63)); u[2] = (char)(0x80 | (cp & 63)); k = 3; }
  else { u[0] = (char)(0xF0 | cp >> 18); u[1] = (char)(0x80 | ((cp >> 12) & 63)); u[2] = (char)(0x80 | ((cp >> 6) & 63)); u[3] = (char)(0x80 | (cp & 63)); k = 4; }
  json_put(b, n, cap, u, k);
}
static int hex4(const char *p) { int v = 0; for (int i = 0; i < 4; ++i) { char c = p[i]; v <<= 4; if (c >= '0' && c <= '9') v |= c - '0'; else if (c >= 'a' && c <= 'f') v |= c - 'a' + 10; else if (c >= 'A' && c <= 'F') v |= c - 'A' + 10; else return -1; } return v; }
static int pstr(jp *j, char **out, size_t *olen) {
  if (j->p >= j->e || *j->p != '"') return -1; j->p++; char *b = NULL; size_t n = 0, cap = 0; json_put(&b, &n, &cap, "", 0);
  while (j->p < j->e && *j->p != '"') {
    if (*j->p != '\\') { const char *s = j->p; while (j->p < j->e && *j->p != '"' && *j->p != '\\') j->p++; json_put(&b, &n, &cap, s, j->p - s); continue; }
    if (++j->p >= j->e) break; char c = *j->p++;
    if (c == 'n') json_put(&b, &n, &cap, "\n", 1); else if (c == 't') json_put(&b, &n, &cap, "\t", 1); else if (c == 'r') json_put(&b, &n, &cap, "\r", 1);
    else if (c == 'b') json_put(&b, &n, &cap, "\b", 1); else if (c == 'f') json_put(&b, &n, &cap, "\f", 1);
    else if (c == 'u') {
      if (j->e - j->p < 4) { free(b); return -1; } int cp = hex4(j->p); if (cp < 0) { free(b); return -1; } j->p += 4;
      if (cp >= 0xD800 && cp < 0xDC00 && j->e - j->p >= 6 && j->p[0] == '\\' && j->p[1] == 'u') { int lo = hex4(j->p + 2); if (lo >= 0xDC00 && lo < 0xE000) { cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00); j->p += 6; } }
      put_utf8(&b, &n, &cap, (unsigned)cp);
    } else json_put(&b, &n, &cap, &c, 1);
  }
  if (j->p >= j->e) { free(b); return -1; } j->p++; *out = b; *olen = n; return 0;
}
static jval *pval(jp *j) {
  ws(j); if (j->p >= j->e || ++j->depth > 200) return NULL;
  jval *v = calloc(1, sizeof *v); v->raw = j->p; char c = *j->p;
  if (c == '"') { v->t = J_STR; if (pstr(j, &v->str, &v->slen)) { free(v); return NULL; } }
  else if (c == '{' || c == '[') {
    v->t = c == '{' ? J_OBJ : J_ARR; char close = c == '{' ? '}' : ']'; j->p++; ws(j); int cap = 0;
    if (j->p < j->e && *j->p == close) j->p++;
    else for (;;) {
      char *key = NULL; size_t kl;
      if (v->t == J_OBJ) { ws(j); if (pstr(j, &key, &kl)) goto bad; ws(j); if (j->p >= j->e || *j->p != ':') { free(key); goto bad; } j->p++; }
      jval *it = pval(j); if (!it) { free(key); goto bad; }
      if (v->n == cap) { cap = cap ? cap * 2 : 8; v->items = realloc(v->items, sizeof(jval *) * cap); v->keys = realloc(v->keys, sizeof(char *) * cap); }
      v->items[v->n] = it; v->keys[v->n] = key; v->n++;
      ws(j); if (j->p < j->e && *j->p == ',') { j->p++; continue; } if (j->p < j->e && *j->p == close) { j->p++; break; } goto bad;
    }
  } else if (j->e - j->p >= 4 && !memcmp(j->p, "true", 4)) { v->t = J_BOOL; v->num = 1; j->p += 4; }
  else if (j->e - j->p >= 5 && !memcmp(j->p, "false", 5)) { v->t = J_BOOL; j->p += 5; }
  else if (j->e - j->p >= 4 && !memcmp(j->p, "null", 4)) { v->t = J_NULL; j->p += 4; }
  else { char *end; char tmp[64]; size_t k = 0; while (j->p + k < j->e && k < 63 && strchr("+-0123456789.eE", j->p[k])) { tmp[k] = j->p[k]; k++; } tmp[k] = 0;
         if (!k) goto bad; v->t = J_NUM; v->num = strtod(tmp, &end); j->p += k; }
  v->rawlen = j->p - v->raw; j->depth--; return v;
bad:
  json_free(v); return NULL;
}
jval *json_parse(const char *s, size_t len) { jp j = {s, s + len, 0}; jval *v = pval(&j); if (!v) return NULL; ws(&j); if (j.p != j.e) { json_free(v); return NULL; } return v; }
void json_free(jval *v) { if (!v) return; for (int i = 0; i < v->n; ++i) { json_free(v->items[i]); if (v->keys) free(v->keys[i]); } free(v->items); free(v->keys); free(v->str); free(v); }
jval *json_get(const jval *o, const char *k) { if (!o || o->t != J_OBJ) return NULL; for (int i = 0; i < o->n; ++i) if (o->keys[i] && !strcmp(o->keys[i], k)) return o->items[i]; return NULL; }
jval *json_at(const jval *a, int i) { return a && a->t == J_ARR && i >= 0 && i < a->n ? a->items[i] : NULL; }
const char *json_str(const jval *v, const char *d) { return v && v->t == J_STR ? v->str : d; }
double json_num(const jval *v, double d) { return v && (v->t == J_NUM || v->t == J_BOOL) ? v->num : d; }
void json_put_str(char **b, size_t *n, size_t *cap, const char *s, size_t len) {
  json_put(b, n, cap, "\"", 1);
  for (size_t i = 0; i < len; ++i) {
    unsigned char c = (unsigned char)s[i]; char e[8];
    if (c == '"') json_put(b, n, cap, "\\\"", 2); else if (c == '\\') json_put(b, n, cap, "\\\\", 2);
    else if (c == '\n') json_put(b, n, cap, "\\n", 2); else if (c == '\r') json_put(b, n, cap, "\\r", 2); else if (c == '\t') json_put(b, n, cap, "\\t", 2);
    else if (c < 0x20) { snprintf(e, sizeof e, "\\u%04x", c); json_put(b, n, cap, e, 6); }
    else { size_t k = i; while (k < len && (unsigned char)s[k] >= 0x20 && s[k] != '"' && s[k] != '\\') k++; json_put(b, n, cap, s + i, k - i); i = k - 1; }
  }
  json_put(b, n, cap, "\"", 1);
}
