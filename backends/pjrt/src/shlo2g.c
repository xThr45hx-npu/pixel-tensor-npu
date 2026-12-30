#include "shlo2g.h"
#include <ctype.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
enum { ND = 8, MAXV = 4096 };
typedef struct { int nd; long d[ND]; } shape;
typedef struct { char n[48]; shape s; int splat; double num; } value;      // splat: a constant with one number, written into the step itself
typedef struct { value v[MAXV]; int n; FILE *g, *w; long pos, need; int first; char *err; size_t room; } ctx;
__attribute__((format(printf, 2, 3))) static int bad(ctx *c, const char *f, ...) { va_list a; va_start(a, f); vsnprintf(c->err, c->room, f, a); va_end(a); return -1; }
static value *look(ctx *c, const char *n) { for (int i = c->n; i--;) if (!strcmp(c->v[i].n, n)) return &c->v[i]; return NULL; }
static const char *name(const char *p, char *o) { int k = 0; if (*p != '%') return NULL; ++p; while ((isalnum((unsigned char)*p) || *p == '_') && k < 46) o[k++] = *p++; o[k] = 0; return p; }
static const char *type(ctx *c, const char *p, shape *s) { p = strstr(p, "tensor<"); if (!p) { bad(c, "no tensor type"); return NULL; } p += 7; s->nd = 0; while (isdigit((unsigned char)*p)) { char *e; const long v = strtol(p, &e, 10); if (*e != 'x' || s->nd == ND) break; s->d[s->nd++] = v; p = e + 1; } if (strncmp(p, "f32>", 4)) { bad(c, "values of type %.12s are not built yet, only f32", p); return NULL; } return p + 4; }
static value *add(ctx *c, const char *n, const shape *s) { if (c->n == MAXV) return NULL; value *v = &c->v[c->n++]; memset(v, 0, sizeof *v); snprintf(v->n, sizeof v->n, "%s", n); v->s = *s; return v; }
static void dims(FILE *f, const shape *s) { fputc('[', f); for (int i = 0; i < s->nd; ++i) fprintf(f, "%s%ld", i ? "," : "", s->d[i]); fputc(']', f); }
static long count(const shape *s) { long n = 1; for (int i = 0; i < s->nd; ++i) n *= s->d[i]; return n; }
static void head(ctx *c) { if (!c->first) fputs(",\n", c->g); c->first = 0; }
static void ref(ctx *c, const value *v) { if (v->splat) fprintf(c->g, "%.9g", v->num); else fprintf(c->g, "{\"n\":\"%s\"}", v->n); }
static int list(const char *p, long *o) { int n = 0; while (*p && *p != ']') { if (isdigit((unsigned char)*p)) { char *e; if (n == ND) return -1; o[n++] = strtol(p, &e, 10); p = e; } else ++p; } return n; }
static int constant(ctx *c, const char *n, const char *p, const char *le) {
  const char *q = strstr(p, "dense<"); if (!q) return bad(c, "constant %%%s", n); q += 6; const char *t = le; while (t > q && strncmp(t, "tensor<", 7)) --t; shape s; if (!type(c, t, &s)) return -1; value *v = add(c, n, &s); if (!v) return bad(c, "too many values"); const long want = count(&s);
  if (*q != '[' && *q != '"') { v->splat = 1; if (!strncmp(q, "0x", 2)) { const uint32_t u = (uint32_t)strtoul(q, NULL, 16); float f; memcpy(&f, &u, 4); v->num = f; if (f - f != 0) return bad(c, "constant %%%s is infinite or no number", n); } else v->num = strtod(q, NULL); return 0; }
  float *f = malloc((size_t)want * 4); long k = 0; if (*q == '"') { q += 3; for (; k < want && isxdigit((unsigned char)*q); ++k) { unsigned char b[4]; for (int i = 0; i < 4; ++i, q += 2) { char h[3] = { q[0], q[1], 0 }; b[i] = (unsigned char)strtoul(h, NULL, 16); } memcpy(f + k, b, 4); } }
  else while (q < t && k < want) { if (*q == '-' || isdigit((unsigned char)*q)) { char *e; f[k++] = strtof(q, &e); q = e; } else ++q; }
  if (k != want) { free(f); return bad(c, "constant %%%s has %ld of %ld values", n, k, want); } head(c); fprintf(c->g, "[\"param\",\"%s\",", n); dims(c->g, &s); fprintf(c->g, ",%ld]", c->pos); fwrite(f, 4, (size_t)want, c->w); c->pos += want; free(f); return 0; }
static void step(ctx *c, const char *n, const char *kind) { head(c); fprintf(c->g, "[\"op\",\"%s\",\"%s\",[", n, kind); }
static int end(ctx *c, const char *n, const shape *s) { fputs("],{},", c->g); dims(c->g, s); fputc(']', c->g); return add(c, n, s) ? 0 : bad(c, "too many values"); }
static int line(ctx *c, const char *l, const char *le) {
  static const struct { const char *s, *g; int n; } EACH[] = { { "add", "add.Tensor", 2 }, { "subtract", "sub.Tensor", 2 }, { "multiply", "mul.Tensor", 2 }, { "divide", "div.Tensor", 2 }, { "negate", "neg.default", 1 }, { "rsqrt", "rsqrt.default", 1 } };
  char n[48], op[64] = "", a[48], b[48]; const char *p = name(l, n); if (!p || strncmp(p, " = ", 3)) return bad(c, "line not understood: %.80s", l); p += 3; if (*p == '"') ++p; int k = 0; while ((isalnum((unsigned char)*p) || *p == '_' || *p == '.') && k < 63) op[k++] = *p++; op[k] = 0; const char *kind = strncmp(op, "stablehlo.", 10) ? op : op + 10;
  if (!strcmp(kind, "constant")) return constant(c, n, p, le); while (p < le && *p != '%') ++p; const char *q = p < le ? name(p, a) : NULL; value *x = q ? look(c, a) : NULL, *y = NULL; if (q && !strncmp(q, ", %", 3)) { q = name(q + 2, b); y = look(c, b); }
  const char *t = le; while (t > l && strncmp(t, "tensor<", 7)) --t; shape s; if (!type(c, t, &s)) return -1;   // the result's type stands last
  for (size_t i = 0; i < sizeof EACH / sizeof *EACH; ++i) if (!strcmp(kind, EACH[i].s)) { if (!x || (EACH[i].n == 2 && !y)) return bad(c, "stablehlo.%s: input missing", kind); step(c, n, EACH[i].g); ref(c, x); if (EACH[i].n == 2) { fputc(',', c->g); ref(c, y); } return end(c, n, &s); }
  if (!x) return bad(c, "stablehlo.%s is not built yet in our JIT's reader", kind);
  if (!strcmp(kind, "dot_general")) { const char *e = strstr(q, "contracting_dims = "); long u[ND], v[ND]; const char *m = e ? strstr(e, "] x [") : NULL; if (!y || !m || m > le || (strstr(q, "batching_dims") && strstr(q, "batching_dims") < le) || list(e + 20, u) != 1 || list(m + 5, v) != 1 || x->s.nd != 2 || y->s.nd != 2 || u[0] != 1 || v[0] != 0) return bad(c, "stablehlo.dot_general: only [words, in] x [in, out] is built"); step(c, n, "mm.default"); ref(c, x); fputc(',', c->g); ref(c, y); return end(c, n, &s); }
  if (!strcmp(kind, "reshape")) { step(c, n, "view.default"); ref(c, x); fputc(',', c->g); dims(c->g, &s); return end(c, n, &s); }
  if (!strcmp(kind, "transpose")) { const char *e = strstr(q, "dims = ["); shape o = { 0 }; if (!e || (o.nd = list(e + 8, o.d)) < 0) return bad(c, "stablehlo.transpose"); step(c, n, "permute.default"); ref(c, x); fputc(',', c->g); dims(c->g, &o); return end(c, n, &s); }
  if (!strcmp(kind, "broadcast_in_dim")) { const char *e = strstr(q, "dims = ["); long u[ND]; int m = e && e < le ? list(e + 8, u) : -1; if (m != x->s.nd) return bad(c, "stablehlo.broadcast_in_dim"); if (x->splat) { value *v = add(c, n, &s); v->splat = 1; v->num = x->num; return 0; } shape o = s; for (int i = 0; i < o.nd; ++i) o.d[i] = 1; for (int i = 0; i < m; ++i) { if (i && u[i] < u[i - 1]) return bad(c, "stablehlo.broadcast_in_dim with dims out of order: write the transpose out first"); o.d[u[i]] = x->s.d[i]; }
    char w[48]; snprintf(w, sizeof w, "%.40s_v", n); step(c, w, "view.default"); ref(c, x); fputc(',', c->g); dims(c->g, &o); if (end(c, w, &o)) return -1; step(c, n, "expand.default"); ref(c, look(c, w)); fputc(',', c->g); dims(c->g, &s); return end(c, n, &s); }
  return bad(c, "stablehlo.%s is not built yet in our JIT's reader", kind); }
int shlo2g(const char *file, const char *dir, char *err, size_t room) {
  FILE *f = fopen(file, "rb"); ctx *c = calloc(1, sizeof *c); c->err = err; c->room = room; c->first = 1; if (!f) { free(c); snprintf(err, room, "%s?", file); return -1; } fseek(f, 0, SEEK_END); const long n = ftell(f); rewind(f); char *t = malloc((size_t)n + 1), p[700]; const size_t got = fread(t, 1, (size_t)n, f); t[got] = 0; fclose(f);
  snprintf(p, sizeof p, "%s/g.json", dir); c->g = fopen(p, "w"); snprintf(p, sizeof p, "%s/w.bin", dir); c->w = fopen(p, "w"); snprintf(p, sizeof p, "%s/io", dir); FILE *io = fopen(p, "w"); int r = 0, in = 0, out = 0; if (!c->g || !c->w || !io) { bad(c, "cannot write to %s", dir); r = -1; } if (!r) fputs("[\n", c->g);
  for (char *l = t; !r && l && *l;) { char *e = strchr(l, '\n'); if (e) *e = 0; while (*l == ' ') ++l; const char *le = l + strlen(l), *q;
    if (!strncmp(l, "func.func", 9)) { if (in++) { r = bad(c, "more than one function"); break; } const char *z = strstr(l, "->"); int k = 0; for (const char *a = l; (a = strstr(a, "%arg")) && (!z || a < z); ++k) { char m[48]; shape s; name(a, m); if (!(a = type(c, a, &s))) { r = -1; break; } head(c); fprintf(c->g, "[\"input\",\"%s\",%d,", m, k); dims(c->g, &s); fputs(",0]", c->g); add(c, m, &s); if (count(&s) > c->need) c->need = count(&s); fprintf(io, "i 11 %ld %d", count(&s) * 4, s.nd); for (int i = 0; i < s.nd; ++i) fprintf(io, " %ld", s.d[i]); fputc('\n', io); } }
    else if (!strncmp(l, "return", 6)) { char m[48]; q = strchr(l, '%'); value *v = q && (q = name(q, m)) ? look(c, m) : NULL; if (!v || v->splat || *q == ',') { r = bad(c, "exactly one computed result is built, not: %.80s", l); break; } head(c); fprintf(c->g, "[\"out\",[{\"n\":\"%s\"}]]", m); fprintf(io, "o 11 %ld %d", count(&v->s) * 4, v->s.nd); for (int i = 0; i < v->s.nd; ++i) fprintf(io, " %ld", v->s.d[i]); fputc('\n', io); out = 1; }
    else if (*l == '%') r = line(c, l, le); l = e ? e + 1 : NULL; }
  if (!r && !out) r = bad(c, "the program has no result"); if (c->g) { fputs("\n]\n", c->g); fclose(c->g); } if (c->w) { for (; c->pos < c->need; ++c->pos) fwrite("\0\0\0\0", 4, 1, c->w); fclose(c->w); }   // g6_graph wants room for every input in w.bin
  if (io) fclose(io); free(t); free(c); return r; }
