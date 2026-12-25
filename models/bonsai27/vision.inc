// vision.inc — pictures for the server: data: URL -> checked file -> bnv_enc (own process, CPU for now, ends after the picture) -> rows. Included by bonsai_serve.inc.
// env: BN_VIS_ENC=path of bnv_enc (default: next to the engine), BN_MMPROJ=picture model (default: Bonsai-27B-mmproj-Q8_0.gguf next to the GGUF), BN_VIS_ROWS=576 (most rows per picture; "detail": "low" = 256),
//      BN_VIS_DEV=cpu|gpu|auto (default cpu. Leave it there: on our phone this picture graph hung the GPU until a reboot; gpu also needs an encoder built with Vulkan as BN_VIS_ENC), BN_VIS_NEED_MB=free memory asked for before the encoder starts
#include <sys/wait.h>
#include "img_head.h"
#include "bnv_proto.h"
#define PIC_IN "<|vision_start|>"
#define PIC_PAD "<|image_pad|>"
#define PIC_OUT "<|vision_end|>"
extern char **environ;
typedef struct { uint8_t *b; size_t nb; ImgHead hd; int maxrows; Pic p; const float *e; } PicIn; typedef struct { PicIn v[MAXPIC]; int n, nenc; double ms; } PicL;   // the pictures of one request, in order
typedef struct { uint64_t h[2]; int n, nx, ny, npos; float *e; unsigned used; } PicC; enum { PICKEEP = 4 }; static PicC g_pc[MAXPIC + PICKEEP]; static unsigned g_pcu;   // rows of the last pictures: the same picture in a new chat is not encoded again
static char g_vis_enc[1024], g_vis_mm[1024]; static int g_vis_cpu = 1, g_vis_need = 2600; static const char *g_vis_no;   // g_vis_no: why pictures are off, NULL = on

static void vis_init(const char *gguf) {                         // looks only at files; nothing is loaded
  const char *e = getenv("BN_VIS_ENC"), *m = getenv("BN_MMPROJ"), *d = getenv("BN_VIS_DEV"); ssize_t k = readlink("/proc/self/exe", g_vis_enc, sizeof g_vis_enc - 16); if (k < 0) k = 0; g_vis_enc[k] = 0;
  if (e) snprintf(g_vis_enc, sizeof g_vis_enc, "%s", e); else { char *s = strrchr(g_vis_enc, '/'); strcpy(s ? s + 1 : g_vis_enc, "bnv_enc"); }
  if (m) snprintf(g_vis_mm, sizeof g_vis_mm, "%s", m); else { const char *s = strrchr(gguf, '/'); snprintf(g_vis_mm, sizeof g_vis_mm, "%.*sBonsai-27B-mmproj-Q8_0.gguf", s ? (int)(s + 1 - gguf) : 0, gguf); }
  if (d) g_vis_cpu = !strcmp(d, "gpu") ? -1 : !strcmp(d, "auto") ? 0 : 1; if (getenv("BN_VIS_NEED_MB")) g_vis_need = atoi(getenv("BN_VIS_NEED_MB"));
  const int64_t id = gguf_find_key(g_gg, "qwen35.rope.dimension_sections"); const int32_t *s = id >= 0 && gguf_get_arr_n(g_gg, id) >= 3 ? gguf_get_arr_data(g_gg, id) : NULL;
  g_vis_no = access(g_vis_enc, X_OK) ? "this server has no picture encoder (bnv_enc)" : access(g_vis_mm, R_OK) ? "the picture model (mmproj) is not there" : !s || s[0] != 11 || s[1] != 11 || s[2] != 10 ? "this model's picture positions are not supported" : g_pb < 2 ? "pictures need the four-token programs" : NULL;
  fprintf(stderr, "[vision] pictures %s%s\n", g_vis_no ? "off: " : "on: encoder ", g_vis_no ? g_vis_no : g_vis_enc);
}
static uint8_t *b64(const char *s, size_t *out) {                // strict: letters, padding only at the end, line breaks allowed; NULL = damaged
  static int8_t T[256]; if (!T['A']) { memset(T, -1, sizeof T); const char *a = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"; for (int i = 0; i < 64; ++i) T[(uint8_t)a[i]] = (int8_t)i; T['A'] = 64; }   // 64 = 'A' (0 marks the empty table)
  uint8_t *o = malloc(strlen(s) / 4 * 3 + 4); size_t n = 0; uint32_t v = 0; int k = 0, pad = 0;
  for (; *s; ++s) { const uint8_t c = (uint8_t)*s; if (c == '\n' || c == '\r') continue; if (c == '=') { ++pad; continue; } if (T[c] < 0 || pad) { free(o); return NULL; } v = v << 6 | (T[c] & 63); if (++k == 4) { o[n++] = v >> 16; o[n++] = v >> 8; o[n++] = v; k = 0; v = 0; } }
  if (k == 1 || pad > 2 || (pad && k + pad != 4)) { free(o); return NULL; } if (k == 2) o[n++] = v >> 4; if (k == 3) { o[n++] = v >> 10; o[n++] = v >> 2; }
  *out = n; return o;
}
static const char *pic_part(const cJSON *x, PicL *pl) {          // {"type": "image_url", "image_url": {"url": "data:image/png;base64,...", "detail": "low"}}; NULL = taken
  const cJSON *u = jget(x, "image_url"); const char *s = cJSON_GetStringValue(cJSON_IsObject(u) ? jget(u, "url") : u), *det = cJSON_IsObject(u) ? cJSON_GetStringValue(jget(u, "detail")) : NULL; if (!s) return "image_url without a url";
  if (g_vis_no) return g_vis_no;
  if (strncasecmp(s, "data:", 5)) return "a picture has to be inside the request as a data: URL (base64); this server fetches nothing from the network";
  const char *c = strchr(s, ','); if (!c || c - s < 12 || strncasecmp(c - 7, ";base64", 7)) return "the data: URL is not base64"; if (strncasecmp(s + 5, "image/", 6)) return "only PNG and JPEG pictures are supported";
  if (pl->n >= MAXPIC) return "more than 16 pictures in one conversation"; if (strlen(c + 1) / 4 > (IMG_MAX_FILE + 100000) / 3) return "the picture file is larger than 20 MB";
  PicIn *p = &pl->v[pl->n]; memset(p, 0, sizeof *p); if (!(p->b = b64(c + 1, &p->nb))) return "the base64 text of the picture is damaged";
  const char *e = img_head(p->b, p->nb, &p->hd); if (e) { free(p->b); return e; }
  static int most; if (!most) { most = getenv("BN_VIS_ROWS") ? atoi(getenv("BN_VIS_ROWS")) : 576; if (most < 64) most = 64; if (most > 2304) most = 2304; } p->maxrows = det && !strcmp(det, "low") && most > 256 ? 256 : most;
  uint64_t a = 0xcbf29ce484222325ull ^ (uint64_t)p->maxrows, q = 0x9e3779b97f4a7c15ull + p->nb; for (size_t i = 0; i < p->nb; ++i) { a = (a ^ p->b[i]) * 0x100000001b3ull; q = (q + p->b[i]) * 0xff51afd7ed558ccdull; q ^= q >> 29; } p->p.h[0] = a; p->p.h[1] = q;
  ++pl->n; return NULL;
}
static void picl_bytes(PicL *pl) { for (int k = 0; k < pl->n; ++k) { free(pl->v[k].b); pl->v[k].b = NULL; } }
static void pc_trim(void) {                                      // keep the last PICKEEP pictures
  for (;;) { int n = 0, o = -1; for (int i = 0; i < MAXPIC + PICKEEP; ++i) if (g_pc[i].e) { ++n; if (o < 0 || g_pc[i].used < g_pc[o].used) o = i; } if (n <= PICKEEP) return; free(g_pc[o].e); g_pc[o].e = NULL; }
}

// ---- the encoder process
static int gone(Req *r);
static pid_t vis_spawn(char *const av[], int in, int out) {
  int n = 0; while (environ[n]) ++n; char **ev = malloc(sizeof(char *) * (n + 1)); int k = 0; for (int i = 0; i < n; ++i) if (strncmp(environ[i], "LD_", 3)) ev[k++] = environ[i]; ev[k] = NULL;   // the engine's LD_LIBRARY_PATH points at Android's own libraries
  const pid_t p = vfork();                                       // no copy of the engine's address space
  if (!p) { dup2(in, 0); dup2(out, 1); if (syscall(__NR_close_range, 3u, ~0u, 0u)) for (int f = 3; f < 65536; ++f) close(f);   // no NPU or model handle goes along
    signal(SIGPIPE, SIG_DFL); signal(SIGINT, SIG_IGN); signal(SIGTERM, SIG_DFL); execve(av[0], av, ev); _exit(127); }
  free(ev); return p;
}
static int vis_read(Req *r, int fd, void *buf, size_t n, double until) {   // 0 = all bytes, 1 = the process ended early, 2 = too slow, 3 = nobody waits for it any more
  char *p = buf;
  while (n) { if (g_quit || gone(r)) return 3; if (now_ms() > until) return 2; struct pollfd f = { fd, POLLIN, 0 }; const int k = poll(&f, 1, 200); if (k < 0 && errno != EINTR) return 1; if (k <= 0) continue; const ssize_t g = read(fd, p, n); if (g < 0 && errno == EINTR) continue; if (g <= 0) return 1; p += g; n -= (size_t)g; }
  return 0;
}
static int vis_run(Req *r, const PicIn *p, int cpu, PicC *o, char *msg, size_t mn) {   // 0 = ok, 10 = bad picture, 11 = encoder failed, 3 = client gone
  int in = (int)syscall(__NR_memfd_create, "picture", 0u), pp[2]; if (in < 0 || pipe(pp)) { if (in >= 0) close(in); snprintf(msg, mn, "no pipe for the picture encoder"); return 11; }
  for (size_t k = 0; k < p->nb;) { const ssize_t w = write(in, p->b + k, p->nb - k); if (w <= 0) { close(in); close(pp[0]); close(pp[1]); snprintf(msg, mn, "no memory for the picture"); return 11; } k += (size_t)w; } lseek(in, 0, SEEK_SET);
  if (in < 3) { const int f = fcntl(in, F_DUPFD, 3); close(in); in = f; } for (int k = 0; k < 2; ++k) if (pp[k] < 3) { const int f = fcntl(pp[k], F_DUPFD, 3); close(pp[k]); pp[k] = f; }
  char rows[16]; snprintf(rows, sizeof rows, "%d", p->maxrows); char *av[] = { g_vis_enc, g_vis_mm, cpu ? "cpu" : "gpu", rows, cpu ? "5" : "4", NULL }; const pid_t pid = vis_spawn(av, in, pp[1]); close(in); close(pp[1]);
  if (pid < 0) { close(pp[0]); snprintf(msg, mn, "cannot start the picture encoder"); return 11; }
  const double until = now_ms() + (cpu ? 240e3 : 60e3); BnvHead h; int rc = vis_read(r, pp[0], &h, sizeof h, until); o->e = NULL; msg[0] = 0;
  if (!rc && !memcmp(h.magic, "BNVE", 4)) { h.msg[sizeof h.msg - 1] = 0; snprintf(msg, mn, "%s", h.msg); rc = 4; }
  else if (!rc && (memcmp(h.magic, "BNV1", 4) || h.dim != D || h.nx < 1 || h.ny < 1 || h.nx > 4096 || h.ny > 4096 || h.n != h.nx * h.ny || h.n > p->maxrows + 64 || h.npos != (h.nx > h.ny ? h.nx : h.ny))) rc = 1;
  else if (!rc) { o->e = malloc((size_t)h.n * D * 4); rc = o->e ? vis_read(r, pp[0], o->e, (size_t)h.n * D * 4, until) : 1; o->n = h.n; o->nx = h.nx; o->ny = h.ny; o->npos = h.npos; }
  close(pp[0]); if (rc && rc != 4) kill(pid, SIGKILL); int st = 0; pid_t w = 0; for (int i = 0; i < 500 && !(w = waitpid(pid, &st, WNOHANG)); ++i) usleep(10000);   // a process stuck in the driver may need a moment
  if (!w) { kill(pid, SIGKILL); fprintf(stderr, "[vision] encoder process %d does not end\n", (int)pid); }
  if (rc) { free(o->e); o->e = NULL; } if (!rc) return 0; if (rc == 3) return 3;
  if (rc == 4 && w == pid && WIFEXITED(st) && WEXITSTATUS(st) == 10) return 10;
  if (!msg[0]) snprintf(msg, mn, rc == 2 ? "the picture encoder took too long" : "the picture encoder stopped (status %x)", (unsigned)st); return 11;
}
static int vis_rows(Req *r, PicL *pl, PicIn *p, char *msg, size_t mn) {   // fills p->p and p->e. 0 = ok, else the HTTP status; -1 = client gone
  for (int i = 0; i < MAXPIC + PICKEEP; ++i) if (g_pc[i].e && g_pc[i].h[0] == p->p.h[0] && g_pc[i].h[1] == p->p.h[1]) { PicC *c = &g_pc[i]; c->used = ++g_pcu; p->e = c->e; p->p.n = c->n; p->p.nx = c->nx; p->p.ny = c->ny; p->p.npos = c->npos; return 0; }
  const long av = mem_avail_mb(); if (av < g_vis_need) { snprintf(msg, mn, "not enough free memory for the picture encoder (%ld MB, needs %d)", av, g_vis_need); return 503; }
  PicC c = { 0 }; const double t0 = now_ms(); int rc = 11;
  if (g_vis_cpu <= 0) { rc = vis_run(r, p, 0, &c, msg, mn); if (rc == 11) { fprintf(stderr, "[vision] GPU: %s\n", msg); if (!g_vis_cpu) { g_vis_cpu = 1; fprintf(stderr, "[vision] the CPU encodes from now on\n"); } } }   // a GPU that failed once is not asked again before a restart
  if (rc == 11 && g_vis_cpu > 0) rc = vis_run(r, p, 1, &c, msg, mn);
  if (rc) return rc == 3 ? -1 : rc == 10 ? 400 : 500;
  int s = -1; for (int i = 0; i < MAXPIC + PICKEEP; ++i) if (!g_pc[i].e) s = i; if (s < 0) { free(c.e); snprintf(msg, mn, "too many pictures"); return 400; }   // cannot happen: trimmed after every request
  c.h[0] = p->p.h[0]; c.h[1] = p->p.h[1]; c.used = ++g_pcu; g_pc[s] = c; p->e = c.e; p->p.n = c.n; p->p.nx = c.nx; p->p.ny = c.ny; p->p.npos = c.npos; const double ms = now_ms() - t0; pl->nenc++; pl->ms += ms;
  fprintf(stderr, "[vision] %s %d x %d (%.1f MB): %d x %d = %d rows in %.2f s\n", p->hd.type == 1 ? "PNG" : "JPEG", p->hd.w, p->hd.h, p->nb / 1e6, c.nx, c.ny, c.n, ms / 1e3); return 0;
}

// ---- pictures and the conversation text
static int pics_same(const PicL *pl, size_t len) {               // the pictures in the first len bytes of the new text are those of the loaded conversation
  for (int i = 0;; ++i) { const int a = i < pl->n && pl->v[i].p.off < len, b = i < g_npic && g_pic[i].off < len; if (a != b) return 0; if (!a) return 1;
    const Pic *x = &pl->v[i].p, *y = &g_pic[i]; if (x->off != y->off || x->h[0] != y->h[0] || x->h[1] != y->h[1]) return 0; }
}
static int tok_span(const struct llama_vocab *vocab, const char *s, size_t a, size_t b, PicL *pl, llama_token *out, int cap, int row0) {   // text [a, b) -> tokens; <|image_pad|> of a picture -> its rows (-1). < 0 = does not fit
  int n = 0;
  for (int k = 0; k < pl->n; ++k) { Pic *p = &pl->v[k].p; if (p->off < a || p->off >= b) continue;
    const int m = llama_tokenize(vocab, s + a, (int)(p->off - a), out + n, cap - n, false, true); if (m < 0 || n + m + p->n > cap) return -1;
    n += m; p->row = row0 + n; for (int i = 0; i < p->n; ++i) out[n++] = -1; a = p->off + strlen(PIC_PAD); }
  const int m = llama_tokenize(vocab, s + a, (int)(b - a), out + n, cap - n, false, true); return m < 0 ? -1 : n + m;
}
