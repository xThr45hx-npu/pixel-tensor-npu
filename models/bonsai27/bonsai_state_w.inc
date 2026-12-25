// bonsai_state.inc — save / load the whole conversation state (KV rows, DeltaNet + conv state, drafter ring, tokens, text) as one file:
// a long document is read once, later sessions continue from it. Files: g_state_dir/<name>.bn27 (names: letters, digits, - and _).
#include <errno.h>
static const char *g_state_dir, *g_state_home;                    // BN_STATE=folder, else $BN_HOME/.bonsai27, else Termux' home (the server runs as root: its own $HOME is another one)
static void st_init(void) {
  static char d[1024]; const char *s = getenv("BN_STATE"), *h = getenv("BN_HOME"); if (!h || !*h) h = "/data/data/com.termux/files/home";
  g_state_home = h; if (s && *s) g_state_dir = s; else { snprintf(d, sizeof d, "%s/.bonsai27", h); g_state_dir = d; }
}
typedef struct { char magic[8]; int32_t pos, nh, textlen, ds_lo, ds_hi, sb, res[2]; } StHead;
static int st_path(const char *name, char *p, size_t n) { if (!g_state_dir) st_init(); if (!*name || strlen(name) > 64) return -1; for (const char *c = name; *c; ++c) if (!strchr("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_", *c)) return -1; snprintf(p, n, "%s/%s.bn27", g_state_dir, name); return 0; }
static int st_io(FILE *f, void *p, size_t n, int save) { return (save ? fwrite(p, 1, n, f) : fread(p, 1, n, f)) == n ? 0 : -1; }
static int st_body(FILE *f, int pos, int save) {
  int e = 0;
  for (int il = 0; il < NL && !e; ++il) {
    if (is_attn(il) && g_w) { static uint8_t *rw[2]; static float *sc[2]; if (!rw[0]) for (int k = 0; k < 2; ++k) { rw[k] = malloc((size_t)SEG * AHD / 2); sc[k] = malloc((size_t)SEG * 4); }   // same file format
      for (int s = 0; s * SEG < pos && !e; ++s) { WSeg *c = g_wseg[il][s]; const int r = pos - s * SEG < SEG ? pos - s * SEG : SEG;
        for (int g = 0; g < KVH && !e; ++g) {
          for (int k = 0; k < 2; ++k) if (save) w_io(il, s, k, g, rw[k], sc[k], r, 1); else memset(rw[k], 0, (size_t)SEG * AHD / 2);
          for (int k = 0; k < 2; ++k) e |= st_io(f, rw[k], (size_t)r * AHD / 2, save); for (int k = 0; k < 2; ++k) e |= st_io(f, sc[k], (size_t)r * 4, save);
          for (int k = 0; k < 2 && !save; ++k) w_io(il, s, k, g, rw[k], sc[k], r, 0); }
        if (!save) { OK(Buffer_FlushCache(c->w.buf), "state flush w"); OK(Buffer_FlushCache(c->ks.buf), "state flush w"); OK(Buffer_FlushCache(c->vs.buf), "state flush w"); } } }
    else if (is_attn(il)) for (int s = 0; s * SEG < pos && !e; ++s) { KSeg *c = g_kseg[il][s]; const size_t r = pos - s * SEG < SEG ? pos - s * SEG : SEG;
      for (int g = 0; g < KVH && !e; ++g) { Buf *b[4] = { &c->kc[g], &c->vc[g], &c->ks[g], &c->vs[g] }; for (int k = 0; k < 4; ++k) { const size_t n = r * (k < 2 ? AHD / 2 : 4); e |= st_io(f, b[k]->host, n, save); if (!save) dcclean(b[k]->host, n); } } }
    else for (int k = 0; k < 2; ++k) { Buf *b = k ? &g_dnC[il][g_dncur[il]] : &g_dnS[il][g_dncur[il]]; if (save) OK(Buffer_InvalidateCache(b->buf), "state inval"); e |= st_io(f, b->host, b->n, save); if (!save) OK(Buffer_FlushCache(b->buf), "state flush"); }
  }
  for (int l = 0; l < DSL && g_ds_npu && !e; ++l) for (int k = 0; k < 2; ++k) { Buf *b = k ? &g_dsV[l] : &g_dsK[l]; e |= st_io(f, b->host, b->n, save); if (!save) OK(Buffer_FlushCache(b->buf), "state flush ds"); }
  return e;
}
// a chat with pictures (BN27ST2): int32 count + the Pic records follow the header. The rows themselves are not needed again: what the model read is in the state. Row and text places are checked on loading.
static const char *st_pics(FILE *f, int npos, int textlen, Pic *P, int *np) {
  int32_t k; if (st_io(f, &k, 4, 0) || k < 1 || k > MAXPIC || st_io(f, P, sizeof(Pic) * k, 0)) return "file is damaged"; long row = 0; size_t off = 0;
  for (int i = 0; i < k; ++i) { const Pic *q = &P[i];
    if (q->nx < 1 || q->ny < 1 || q->nx > 4096 || q->ny > 4096 || q->n != q->nx * q->ny || q->npos != (q->nx > q->ny ? q->nx : q->ny) || q->row < row || (long)q->row + q->n > npos || (textlen && (q->off < off || q->off >= (size_t)textlen))) return "file is damaged"; row = (long)q->row + q->n; off = q->off + 1; }
  *np = k; return NULL;
}
static const char *state_save(const char *name, const llama_token *tk, int nh, int pos, const char *text, size_t textlen) {   // NULL = ok
  char p[1024], t[1040]; if (st_path(name, p, sizeof p)) return "bad name"; if (!pos) return "nothing to save yet";
  redo_finish(); q_drain(); struct stat sd; mkdir(g_state_dir, 0700); if (stat(g_state_dir, &sd)) return "no state folder"; snprintf(t, sizeof t, "%s.tmp", p);
  FILE *f = fopen(t, "wb"); if (!f) return strerror(errno); setvbuf(f, NULL, _IOFBF, 1 << 20);
  StHead h = { "BN27ST1", pos, nh, (int32_t)textlen, g_ds_npu ? g_ds_lo : 0, g_ds_npu ? g_ds_hi : 0, g_sb, { 0 } };
  if (g_npic) h.magic[6] = '2'; int32_t np = g_npic;
  int e = st_io(f, &h, sizeof h, 1); if (np) e |= st_io(f, &np, 4, 1) | st_io(f, g_pic, sizeof(Pic) * np, 1); e |= st_io(f, (void *)tk, sizeof(llama_token) * nh, 1); if (textlen) e |= st_io(f, (void *)text, textlen, 1); e |= st_body(f, pos, 1);
  e |= fflush(f) | fsync(fileno(f)) | fchmod(fileno(f), 0600) | fchown(fileno(f), sd.st_uid, sd.st_gid); if (fclose(f) || e || rename(t, p)) { unlink(t); return "write failed (disk full?)"; }
  if (sd.st_uid == 0) { struct stat h2; if (!stat(g_state_home, &h2)) { (void)!chown(g_state_dir, h2.st_uid, h2.st_gid); (void)!chown(p, h2.st_uid, h2.st_gid); } }   // folder just created by root
  return NULL;
}
static const char *state_load(const char *name, llama_token *tk, int *nh, int *pos, char **text, size_t *textlen) {   // on error the state is reset (pos = 0)
  char p[1024]; if (st_path(name, p, sizeof p)) return "bad name"; FILE *f = fopen(p, "rb"); if (!f) return "no such saved chat"; setvbuf(f, NULL, _IOFBF, 1 << 20);
  StHead h; const char *err = NULL; Pic P[MAXPIC]; int np = 0; if (st_io(f, &h, sizeof h, 0) || (memcmp(h.magic, "BN27ST1", 8) && memcmp(h.magic, "BN27ST2", 8)) || h.pos < 1 || h.nh < h.pos || h.nh - h.pos > 1 || h.textlen < 0 || h.ds_lo < 0 || h.ds_hi < h.ds_lo || h.ds_hi - h.ds_lo > DSW) { fclose(f); return "not a saved chat"; }
  if (h.sb != g_sb || h.nh >= g_ctx - 64) { fclose(f); return "saved by another engine setup, or longer than this context (-c)"; }
  if (h.magic[6] == '2' && (err = st_pics(f, h.pos, h.textlen, P, &np))) { fclose(f); return err; }
  chat_reset(); *pos = *nh = 0; if (!natt_reserve(h.pos + MAXB)) { fclose(f); return "not enough free memory for this chat"; }
  char *tx = malloc((size_t)h.textlen + 1); if (st_io(f, tk, sizeof(llama_token) * h.nh, 0) || (h.textlen && st_io(f, tx, h.textlen, 0)) || st_body(f, h.pos, 0) || fgetc(f) != EOF) err = "file is damaged";
  for (int i = 0, k = 0; !err && i < h.nh; ++i) { while (k < np && i >= P[k].row + P[k].n) ++k; const int in = k < np && i >= P[k].row; if (in ? tk[i] != -1 : tk[i] < 0 || tk[i] >= g_nv) err = "file is damaged"; }
  fclose(f); if (err) { free(tx); chat_reset(); return err; }
  tx[h.textlen] = 0; if (text) { *text = tx; *textlen = h.textlen; } else free(tx);
  if (g_ds) dspark_reset(g_ds, h.pos);
  if (g_ds_npu) { dsn_reset(h.ds_lo); g_ds_hi = h.ds_hi; for (int q = h.ds_lo; q < h.ds_hi; ++q) for (int r = 0; r < 40; ++r) g_dsMask.host[(size_t)r * DSW + q % DSW] = 0.0f; OK(Buffer_FlushCache(g_dsMask.buf), "flush dsmask"); }
  memcpy(g_pic, P, sizeof(Pic) * np); g_npic = np; *pos = h.pos; *nh = h.nh; return NULL;
}
