// count_allocs.h — TEST ONLY: include it before a .c file under test; live / files = blocks and FILEs that were not given back (LeakSanitizer does not run on Android)
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static long live, files;
static void *cm(size_t n) { void *p = malloc(n); live += p != NULL; return p; }
static void *cc(size_t a, size_t b) { void *p = calloc(a, b); live += p != NULL; return p; }
static void *cr(void *q, size_t n) { void *p = realloc(q, n); live += p && !q; return p; }
static int cp(void **p, size_t a, size_t n) { const int e = posix_memalign(p, a, n); live += !e; return e; }
static void cf(void *p) { live -= p != NULL; free(p); }
static char *cs(const char *s) { char *p = strdup(s); live += p != NULL; return p; }
static FILE *co(const char *p, const char *m) { FILE *f = fopen(p, m); files += f != NULL; return f; }
static int cl(FILE *f) { --files; return fclose(f); }
#define malloc cm
#define calloc cc
#define realloc cr
#define posix_memalign cp
#define free cf
#define strdup cs
#define fopen co
#define fclose cl
