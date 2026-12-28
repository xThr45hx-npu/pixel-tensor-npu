// LFM2.5-8B-A1B / LFM2.5-24B-A2B engine (see engine.h, README.md; the 24B is described by <assets>/arch.txt): decode chain + batched prefill, extended with
// evaluation at any position, logits for CPU sampling, conv-state snapshots / restore and truncation for multi-turn reuse.
// Conv state rule: cur[l] is the buffer holding the current conv state of layer l. The NPU writes cs[l][0/1] (decode ping-pong) and
// pcs[l][bank][chunk] (prefill, one per chunk so every chunk end stays readable); the host never writes them. A restore goes through
// host-written csr[l] buffers (cur[l] = csr[l]).
// Canonical computation: prefill chunks are cut at absolute multiples of PM, so a token's numerics depend only on the token ids and the
// partition, not on where an earlier request stopped. canon = end of the run of full aligned chunks from position 0; asn[] = conv state at
// each of those boundaries. lfm_prompt() resumes only from such points (or an exact earlier prompt end), so a request's result does not
// depend on the history before it.
#include "engine.h"
#include "npu_g6.h"
#include <arm_neon.h>
#include <fcntl.h>
#include <linux/dma-heap.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <pthread.h>
#include "pack24.h"
#include <zstd.h>

#define D 2048
#define NLMAX 40   /* layers: 8B 24, 24B 40 (e->nl) */
#define NV 128000
#define SEG 4096
#define NB 1024           /* smallest attention cache bucket (the base programs in progs/ and pf/) */
#define NBMAX 4096        /* largest bucket = one mirror segment (SEG) */
#define NBK 3
static const int BKS[NBK] = { 1024, 2048, 4096 };   /* bucket k programs: <progs>/b<B>/sp_a<l>, <pf>/b<B>/sp_a<l> (k >= 1) */
#define HD 64
#define KVH 8
#define LOOP_CTL 0x20000
#define LOOP_XS 0x21000
#define LOOP_OS 0x20000
#define LOOP_ROW 0x2000
#define MAXSEG 32         /* mirror segments: context up to 131072 */
#define NSNAP 24   // slots 0..7: after multi-token evals (prompt ends), 8..23: after single-token steps (so long generations cannot evict prompt ends)
// kernel dir: the looped expert program exprot_m16_loop + lfm2moe_expert_rot_m16.g6map (HF xThr45hx/LFM2.5-8B-A1B-Tensor_G6,
// Tensor_G6_kernels/); set LFM_KERNELS, default ./kernels
static const char *kdir(void) { const char *e = getenv("LFM_KERNELS"); return e && *e ? e : "kernels"; }
#define is_attn(l) (e->att[l])    /* attention layer (8B: 2 6 10 14 18 21; 24B: 2 6 .. 38) */
#define has_conv(l) (!e->att[l])

typedef struct { int pos, ce; float *data; } snap;   // ce: taken inside a canonical prompt body (lfm_prompt)
struct lfm_engine {
  g6_dev *d; const uint8_t *G; long eoff; double tstart;
  void *gr[NLMAX], *gf, *ge[NLMAX];
  g6_buf *xin, *cosb, *sinb, *zE, *zw, *lg, *nid;
  int nbk, ctx; void *grb[NBK][NLMAX], *pgb[NBK][NLMAX]; g6_buf *maskb[NBK], *pmaskb[NBK][8]; int mlastb[NBK][8]; g6_buf *p1c[NLMAX][8]; int np1c[NLMAX];   /* cache buckets; shared attention p1 buffers */
  g6_buf *x2[NLMAX], *cs[NLMAX][2], *csr[NLMAX], *ein[NLMAX], *xrv[NLMAX], *idv[NLMAX], *eout[NLMAX], *Ev[NLMAX], *wb[NLMAX];
  g6_buf *kc[NLMAX], *ks[NLMAX], *vc[NLMAX], *vs[NLMAX], *kn[NLMAX], *vn[NLMAX]; int v8[NLMAX], k8[NLMAX];   /* cache formats: 1 = int8, 0 = packed uint4 */
  g6_buf *cur[NLMAX], *pcs[NLMAX][2][8]; int pbank, canon, body; snap *asn; int nasn;
  int n_past, pf_min, kv_hi, head_ok; int32_t *hist; float *logits; int logits_ok;   // kv_hi: mirror cells [0, kv_hi) may hold data; head_ok: logits / argmax belong to the last token
  snap snaps[NSNAP]; int snap_next_p, snap_next_s;
  // prefill
  int PM, GC, NBLK, NCALL; void *pg[NLMAX];
  int tnpu; struct pool *pool;   /* tnpu: sum vendor TPU-work time of prefill requests (LFM_NPUT=1); pool: combine threads (LFM_CT) */
  int PB, NCMAX, PPC, IDXO; size_t PXS, POS, PCTL, PINSZ, POUTSZ;   /* PPC passes per call, idx[] at control + 4*IDXO */
  void *gx16[NLMAX], *gx32[NLMAX], *gp[NLMAX];   /* prefill expert passes: PB rows each (16 or 32) */
  g6_buf *pxa[8], *pxo[8][2], *px2[8], *pxr[8], *pid[8], *pw[8], *pkn[8], *pvn[8], *psel[8], *pcos[8], *psin[8], *pfin, *pein, *peout, *piv[64], *pov[64];
  int *slot, *bexp;
  lfm_stats st;
  // long context (positions >= SEG): mirrors hold nseg segments; attention layers run apre -> segc (old segments, then the current
  // segment's earlier cells) -> apost, carrying (o / l, m, l) through the chain: o normalized, m and l in template units
  int nseg, lng, lngp, pfch;   /* pfch: every prefill chunk through apre -> segc -> apost (no fused prefill attention programs) */ g6_buf *kcv[NLMAX][MAXSEG], *ksv[NLMAX][MAXSEG], *vcv[NLMAX][MAXSEG], *vsv[NLMAX][MAXSEG];
  void *lapre[NLMAX], *lapost[NLMAX], *lseg[NBK], *lpapre[NLMAX], *lpapost[NLMAX], *lpseg[NBK];
  int fzB, fzk; void *gfz[NLMAX];   /* decode-chain models: fused segment-0 attention at one cache bucket (arch "dfused B": <progs>/b<B>/sp_a<l>) */
  g6_buf *xa[NLMAX], *qa, *co[2], *cm[2], *cl[2], *mfull, *pq, *pco[2], *pcm[2], *pcl[2], *pmfull;
  g6_buf *dbo, *dbpo; int dbpos, dbp0, dbV;                /* TEST: the last attention layer's final carry (decode / last prefill chunk) */
  // model shape (8B defaults; <assets>/arch.txt for the 24B): layers, attention layers, RoPE base, embedding rows bf16 / Q6_K, combine rows
  // (4; 8 for two-tier experts: hot int4 rows 0..3, cold int2 rows 4..7), decode attention always through the chain (dch)
  int nl, att[NLMAX], lastatt, q6k, ER, tier, H, dch; double rope; void *gc[NLMAX]; g6_buf *ecv[NLMAX], *hmb[NLMAX];   /* gc: cold-tier expert call (ge = hot); ecv: rows 4.. of eout */
  int Hl[NLMAX], rank[NLMAX][64];   /* two-tier: per layer hot count and slot order (rank[id] < Hl: hot slot rank, else cold slot rank - Hl); hmb: float [64] 1 = hot (mixer input) */
};

// Small fork-join pool: pool_run(p, fn, arg, n) runs fn(arg, a, b) over [0, n) split into nt parts (part 0 on the caller).
typedef void (*pool_fn)(void *arg, int a, int b);
typedef struct pool { int nt, gen, left, n; pool_fn fn; void *arg; pthread_mutex_t mu; pthread_cond_t go, fin; pthread_t th[8]; struct { struct pool *p; int id; } w[8]; } pool;
static void *pool_worker(void *x) {
  pool *p = ((struct { pool *p; int id; } *)x)->p; const int id = ((struct { pool *p; int id; } *)x)->id; int seen = 0;
  for (;;) { pthread_mutex_lock(&p->mu); while (p->gen == seen) pthread_cond_wait(&p->go, &p->mu); seen = p->gen; const pool_fn fn = p->fn; void *arg = p->arg; const int n = p->n; pthread_mutex_unlock(&p->mu);
    fn(arg, (int)((long)n * id / p->nt), (int)((long)n * (id + 1) / p->nt));
    pthread_mutex_lock(&p->mu); if (--p->left == 0) pthread_cond_signal(&p->fin); pthread_mutex_unlock(&p->mu); }
  return NULL;
}
static pool *pool_new(int nt) {
  if (nt < 2) return NULL; if (nt > 8) nt = 8; pool *p = calloc(1, sizeof *p); p->nt = nt; pthread_mutex_init(&p->mu, NULL); pthread_cond_init(&p->go, NULL); pthread_cond_init(&p->fin, NULL);
  for (int i = 1; i < nt; ++i) { p->w[i].p = p; p->w[i].id = i; if (pthread_create(&p->th[i], NULL, pool_worker, &p->w[i])) { p->nt = i; break; } }
  return p;
}
static void pool_run(pool *p, pool_fn fn, void *arg, int n) {
  if (!p || n < 2 * p->nt) { fn(arg, 0, n); return; }
  pthread_mutex_lock(&p->mu); p->fn = fn; p->arg = arg; p->n = n; p->left = p->nt - 1; p->gen++; pthread_cond_broadcast(&p->go); pthread_mutex_unlock(&p->mu);
  fn(arg, 0, (int)((long)n / p->nt));
  pthread_mutex_lock(&p->mu); while (p->left) pthread_cond_wait(&p->fin, &p->mu); pthread_mutex_unlock(&p->mu);
}
static int wait_req(lfm_engine *e, void *r, int cat) {  /* g6_wait, plus vendor timing per request category when LFM_NPUT=1 */
  if (!e->tnpu) return g6_wait(r); double t[3] = { 0 }; const int rc = g6_wait_timing(r, t); e->st.npu_ms += t[2];
  e->st.tpu_c[cat] += t[2]; e->st.ovh_c[cat] += t[0] - t[2]; e->st.n_c[cat]++; return rc;
}
static g6_buf *alloc_uc(g6_dev *d, size_t n) {           // uncached dma-buf: host writes land in memory directly
  n = (n + 4095) & ~(size_t)4095; int h = open("/dev/dma_heap/system-uncached", O_RDONLY | O_CLOEXEC); if (h < 0) { perror("system-uncached"); return NULL; }
  struct dma_heap_allocation_data a = { .len = n, .fd_flags = O_RDWR | O_CLOEXEC }; if (ioctl(h, DMA_HEAP_IOCTL_ALLOC, &a) < 0) { perror("alloc"); close(h); return NULL; } close(h);
  g6_buf *b = g6_import_fd(d, (int)a.fd, n, 1); if (!b) return NULL; memset(b->host, 0, n); return b;
}
static g6_buf *alloc0(g6_dev *d, size_t n) { n = (n + 63) & ~(size_t)63; g6_buf *b = g6_alloc(d, n); if (!b) { fprintf(stderr, "[lfm] alloc %zu\n", n); return NULL; } memset(b->host, 0, n); g6_flush(b); return b; }
static inline void civac(const void *p, size_t n) {    // clean+invalidate CPU cache lines of [p, p+n) before reading NPU output rows (EL0 DC CIVAC)
  uintptr_t a = (uintptr_t)p & ~(uintptr_t)63; const uintptr_t e = (uintptr_t)p + n;
  for (; a < e; a += 64) __asm__ volatile("dc civac, %0" ::"r"(a) : "memory");
  __asm__ volatile("dsb ish" ::: "memory");
}
static inline float amax_n(const float *x) { float32x4_t m = vdupq_n_f32(0); for (int i = 0; i < HD; i += 4) m = vmaxq_f32(m, vabsq_f32(vld1q_f32(x + i))); return vmaxvq_f32(m); }
static void quant_k(const float *k, int8_t *c, float *s) { const float am = amax_n(k); *s = am / 127; const float iv = am > 0 ? 127 / am : 1; for (int i = 0; i < HD; ++i) c[i] = (int8_t)lrintf(k[i] * iv); }
static void quant_v(const float *v, uint8_t *pk, float *s) {
  const float am = amax_n(v); float be = INFINITY, bs = 1e-12f; static const float fr[5] = { 1.0f, 0.9f, 0.8f, 0.7f, 0.6f };
  for (int f = 0; f < 5; ++f) { const float sc = fmaxf(am * fr[f] / 7, 1e-12f), iv = 1 / sc; float er = 0;
    for (int i = 0; i < HD; ++i) { float q = fminf(fmaxf(rintf(v[i] * iv), -8), 7), r = v[i] - q * sc; er += r * r; } if (er < be) { be = er; bs = sc; } }
  *s = bs; const float iv = 1 / bs;
  for (int i = 0; i < HD; i += 2) { int a = (int)fminf(fmaxf(rintf(v[i] * iv), -8), 7) + 8, b = (int)fminf(fmaxf(rintf(v[i + 1] * iv), -8), 7) + 8; pk[i / 2] = (uint8_t)(a | b << 4); }
}
static void kv_write(lfm_engine *e, int l, const float *K, const float *V, int pos) {   // one token's K/V rows (8 heads) into the mirror
  for (int h = 0; h < KVH; ++h) { const size_t cell = (size_t)(pos / SEG) * KVH * SEG + (size_t)h * SEG + pos % SEG; int8_t q8[HD]; uint8_t q4[HD / 2]; float s1, s2;
    if (e->k8[l]) { quant_k(K + h * HD, q8, &s1); memcpy((int8_t *)e->kc[l]->host + cell * HD, q8, HD); } else { quant_v(K + h * HD, q4, &s1); memcpy((uint8_t *)e->kc[l]->host + cell * (HD / 2), q4, HD / 2); }   /* uint4 K: the rows arrive rotated */
    memcpy((float *)e->ks[l]->host + cell, &s1, 4);
    if (e->v8[l]) { quant_k(V + h * HD, q8, &s2); memcpy((int8_t *)e->vc[l]->host + cell * HD, q8, HD); } else { quant_v(V + h * HD, q4, &s2); memcpy((uint8_t *)e->vc[l]->host + cell * (HD / 2), q4, HD / 2); }
    memcpy((float *)e->vs[l]->host + cell, &s2, 4); }
  if (pos + 1 > e->kv_hi) e->kv_hi = pos + 1;
}
static float f16f(uint16_t h) { _Float16 x; memcpy(&x, &h, 2); return (float)x; }
static void embed_row(const lfm_engine *e, int tok, float *dst) {
  if (e->q6k) {                                          // Q6_K rows (24B GGUF): 8 blocks of 256 = ql[128] qh[64] int8 sc[16] fp16 d (ggml dequantize_row_q6_K)
    const uint8_t *b = e->G + e->eoff + (size_t)tok * (D / 256) * 210;
    for (int k = 0; k < D / 256; ++k, b += 210) { const uint8_t *ql = b, *qh = b + 128; const int8_t *sc = (const int8_t *)(b + 192); uint16_t dh; memcpy(&dh, b + 208, 2); const float d = f16f(dh); float *y = dst + k * 256;
      for (int n = 0; n < 256; n += 128, y += 128, ql += 64, qh += 32, sc += 8) for (int l = 0; l < 32; ++l) { const int is = l / 16;
        y[l] = d * sc[is] * (float)((int8_t)((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32); y[l + 32] = d * sc[is + 2] * (float)((int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32);
        y[l + 64] = d * sc[is + 4] * (float)((int8_t)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32); y[l + 96] = d * sc[is + 6] * (float)((int8_t)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32); } }
    return; }
  const uint16_t *er = (const uint16_t *)(e->G + e->eoff + (size_t)tok * D * 2); for (int i = 0; i < D; ++i) { uint32_t u = (uint32_t)er[i] << 16; memcpy(&dst[i], &u, 4); }
}
static void rope_row(const lfm_engine *e, int pos, float *c, float *s) { for (int i = 0; i < 32; ++i) { const double th = pos * pow(e->rope, -i / 32.0); c[i] = c[i + 32] = (float)cos(th); s[i] = s[i + 32] = (float)sin(th); } }
static g6_buf *cs_next(lfm_engine *e, int l) { return e->cur[l] == e->cs[l][0] ? e->cs[l][1] : e->cs[l][0]; }   // decode output buffer

int lfm_set_pb(lfm_engine *e, int pb) {                 // rows per prefill expert pass: 16 (deployed program) or 32 (exprot_m32_loop, same weights)
  if (pb != 16 && pb != 32) return -1; if (pb == 32 && !e->gx32[2]) return -1;
  for (int c = 0; c < e->NCALL; ++c) { g6_view_free(e->piv[c]); g6_view_free(e->pov[c]); e->piv[c] = e->pov[c] = NULL; }
  e->PB = pb; e->PCTL = (size_t)pb * 0x2000; e->PXS = e->PCTL + 0x1000; e->POS = e->PCTL;
  e->NBLK = (4 * e->PM * e->GC + pb - 1) / pb + (e->tier ? 64 : 32);   /* + one partial block per expert */
  e->PPC = pb == 32 ? e->NBLK : 16; e->IDXO = pb == 32 ? 64 : 0;   /* exprot_m32_loop reads idx[] at control+0x100 (up to 960 passes): one call per layer */
  e->NCALL = (e->NBLK + e->PPC - 1) / e->PPC;
  if ((size_t)e->NCALL * e->PPC * e->PXS > e->PINSZ || (size_t)e->NCALL * e->PPC * e->POS > e->POUTSZ) return -1;
  for (int l = 0; l < e->nl; ++l) e->gp[l] = pb == 32 ? e->gx32[l] : e->gx16[l];
  for (int c = 0; c < e->NCALL; ++c) { e->piv[c] = g6_view(e->d, e->pein, (size_t)c * e->PPC * e->PXS, (size_t)e->PPC * e->PXS); e->pov[c] = g6_view(e->d, e->peout, (size_t)c * e->PPC * e->POS, (size_t)e->PPC * e->POS); if (!e->piv[c] || !e->pov[c]) return -1; }
  return 0;
}
static void mask_local(lfm_engine *e, int lc); static void mask_from(lfm_engine *e, int pos);
#define ASN_FAR 1024                                     /* canonical snapshots: every PM up to SEG, then every ASN_FAR */
static int asn_slot(const lfm_engine *e, int b) {          /* asn index of boundary b (> 0), -1 if none */
  if (b <= 0 || !e->PM || b % e->PM) return -1; if (b <= SEG) return b / e->PM - 1; if (b % ASN_FAR) return -1;
  const int k = SEG / e->PM - 1 + (b - SEG) / ASN_FAR; return k < e->nasn ? k : -1;
}
static int FORCE_BK = 0, FORCE_LONG = 0;                 /* TEST: lfm_debug_force_bucket / lfm_debug_force_long */                                  /* TEST: lfm_debug_force_bucket */
static int bucket_of(const lfm_engine *e, int cells) {    /* smallest cache bucket holding cells [0, cells) */
  for (int k = FORCE_BK < e->nbk ? FORCE_BK : 0; k < e->nbk; ++k) if (cells <= BKS[k]) return k; return e->nbk - 1;
}
void lfm_debug_force_bucket(lfm_engine *e, int k) { (void)e; FORCE_BK = k; }
int lfm_debug_attn(lfm_engine *e, int prefill, lfm_debug_attn_t *a) {   /* TEST: q + final carry of the last long-path attention call */
  g6_buf *q = prefill ? e->pq : e->qa, *o = prefill ? e->dbpo : e->dbo; const int l = e->lastatt; if (!q || !o) return -1;   /* the last attention layer */
  const int rr = prefill ? 4 * e->PM : 4; civac(q->host, (size_t)KVH * rr * HD * 4); civac(o->host, (size_t)KVH * rr * HD * 4);
  a->q = q->host; a->o = o->host; a->rows = rr; a->p0 = prefill ? e->dbp0 : e->dbpos; a->nv = prefill ? e->dbV : 1; a->layer = l; a->seg = SEG; a->kvh = KVH; a->hd = HD;
  a->kc = e->kc[l]->host; a->ks = e->ks[l]->host; a->vc = e->vc[l]->host; a->vs = e->vs[l]->host; a->v8 = e->v8[l]; return 0;
}
int lfm_debug_force_long(lfm_engine *e, int on) { if (on && !(e->lng && (!e->PM || e->lngp))) return -1; FORCE_LONG = on; return 0; }   /* TEST: the segmented chain also in segment 0 */   /* TEST: use bucket >= k (same inputs through bigger-cache programs) */
static void *bind_attn(lfm_engine *e, g6_prog *pr, const char *dir, int l) {   /* bind an attention program; p1 shared with an identical one */
  char pth[700]; snprintf(pth, sizeof pth, "%s/p1.bin", dir); FILE *f = fopen(pth, "rb"); if (!f) return NULL;
  fseek(f, 0, SEEK_END); const long n = ftell(f); fseek(f, 0, SEEK_SET); char *b = malloc(n); if (fread(b, 1, n, f) != (size_t)n) { fclose(f); free(b); return NULL; } fclose(f);
  for (int i = 0; i < e->np1c[l]; ++i) if (e->p1c[l][i]->size >= (size_t)n && !memcmp(e->p1c[l][i]->host, b, n)) { free(b); return g6_bind_buf(e->d, pr, e->p1c[l][i]); }
  if (e->np1c[l] >= 8) { free(b); return NULL; }
  g6_buf *pb = g6_alloc(e->d, n); if (!pb) { free(b); return NULL; } memcpy(pb->host, b, n); free(b); g6_flush(pb); e->p1c[l][e->np1c[l]++] = pb; return g6_bind_buf(e->d, pr, pb);
}
static int load_buckets(lfm_engine *e, const char *base, void *(*out)[NLMAX], void *const *b0) {   /* bucket programs found in <base>/b<B>/ */
  int nb = 1; char pth[700]; for (int l = 0; l < e->nl; ++l) out[0][l] = b0[l];
  for (int k = 1; k < NBK; ++k) { int ok = 1;
    for (int l = 0; l < e->nl && ok; ++l) { out[k][l] = b0[l]; if (!is_attn(l)) continue; snprintf(pth, sizeof pth, "%s/b%d/sp_a%d/p1.bin", base, BKS[k], l); if (access(pth, R_OK)) { ok = 0; break; }
      snprintf(pth, sizeof pth, "%s/b%d/sp_a%d", base, BKS[k], l); g6_prog *pr = g6_load(e->d, pth); ok = pr && (out[k][l] = bind_attn(e, pr, pth, l)); }
    if (!ok) break; nb = k + 1; }
  return nb;
}
typedef struct { const uint8_t *G; const long *off, *st; const int *perm; int H; const pk24_map *mh, *mc; char *bh, *bc; int next, fail; pthread_mutex_t mu; const uint8_t *x2; int x2z; } pk24_job;
static void *pk24_worker(void *a) {                       /* two-tier layer packing: slot j < H -> hot buffer (int4), else cold (int2) */
  pk24_job *j = a; float *none = NULL;
  for (;;) { pthread_mutex_lock(&j->mu); const int s = j->next++; pthread_mutex_unlock(&j->mu); if (s >= 64) return NULL; const int x = j->perm[s], hot = s < j->H;   /* slot s = rank s */
    const pk24_map *m = hot ? j->mh : j->mc; char *dst = (hot ? j->bh : j->bc) + (size_t)(hot ? s : s - j->H) * pk24_p1_size(m);
    if (!hot && j->x2) {                                  /* trained int2 codes (LFM_X2DIR): raw .bin, or .x2z delta vs the phone's RTN */
      const uint8_t *g = j->G + j->off[0] + (size_t)x * j->st[0], *u = j->G + j->off[1] + (size_t)x * j->st[1], *dn = j->G + j->off[2] + (size_t)x * j->st[2];
      const uint8_t *rec = j->x2 + 16 + (size_t)x * PK24_X2_REC; uint8_t *tmp = NULL;
      if (j->x2z) { tmp = malloc(PK24_X2_REC); if (!tmp) { j->fail = 1; continue; } memcpy(tmp, rec, PK24_X2_REC); pk24_x2_xor_rtn(tmp, m, g, u, dn); rec = tmp; }
      if (pk24_expert_x2(dst, m, rec)) j->fail = 1; free(tmp); continue; }
    if (pk24_expert_q40(dst, m, j->G + j->off[0] + (size_t)x * j->st[0], j->G + j->off[1] + (size_t)x * j->st[1], j->G + j->off[2] + (size_t)x * j->st[2], none)) j->fail = 1; }
}
lfm_engine *lfm_open(const lfm_opts *o) {
  lfm_engine *e = calloc(1, sizeof *e); char pth[700], gp[512]; int nstop, stops[8]; long xoff[NLMAX][3], xst[NLMAX][3];
  e->pf_min = o->pf_min > 0 ? o->pf_min : 8; e->tstart = g6_now_ms(); e->tnpu = getenv("LFM_NPUT") && atoi(getenv("LFM_NPUT")) == 1;
  e->pool = pool_new(getenv("LFM_CT") ? atoi(getenv("LFM_CT")) : 1);   /* combine threads (default 1 until measured) */
  { snprintf(pth, sizeof pth, "%s/model.txt", o->assets); FILE *f = fopen(pth, "r"); if (!f || fscanf(f, "%511s %ld %d", gp, &e->eoff, &nstop) != 3) { fprintf(stderr, "[lfm] %s\n", pth); return NULL; }
    for (int i = 0; i < nstop && i < 8; ++i) if (fscanf(f, "%d", &stops[i]) != 1) return NULL; fclose(f); }
  { snprintf(pth, sizeof pth, "%s/experts.txt", o->assets); FILE *f = fopen(pth, "r"); int l; if (!f) return NULL;
    while (fscanf(f, "%d", &l) == 1 && l >= 0 && l < NLMAX) for (int j = 0; j < 3; ++j) if (fscanf(f, "%ld %ld", &xoff[l][j], &xst[l][j]) != 2) return NULL; fclose(f); }
  e->nl = 24; e->rope = 5000000.0; e->ER = 4; e->H = -1; { static const int A8[] = { 2, 6, 10, 14, 18, 21 }; for (int i = 0; i < 6; ++i) e->att[A8[i]] = 1; }   /* 8B */
  char xp[4][600] = { "", "", "", "" };
  { snprintf(pth, sizeof pth, "%s/arch.txt", o->assets); FILE *f = fopen(pth, "r");   /* other models: layers N / attn l.. / rope B / embed q6k / experts hot cold maph mapc / hot H / dchain 1 */
    if (f) { char k[32] = ""; int ok = 1; memset(e->att, 0, sizeof e->att);
      while (ok && fscanf(f, "%31s", k) == 1) {
        if (!strcmp(k, "layers")) ok = fscanf(f, "%d", &e->nl) == 1 && e->nl > 2 && e->nl <= NLMAX;
        else if (!strcmp(k, "attn")) { int a; while (fscanf(f, "%d", &a) == 1) { if (a < 2 || a >= NLMAX) ok = 0; else e->att[a] = 1; } }
        else if (!strcmp(k, "rope")) ok = fscanf(f, "%lf", &e->rope) == 1;
        else if (!strcmp(k, "embed")) { char v[16]; ok = fscanf(f, "%15s", v) == 1; e->q6k = !strcmp(v, "q6k"); }
        else if (!strcmp(k, "experts")) { ok = fscanf(f, "%599s %599s %599s %599s", xp[0], xp[1], xp[2], xp[3]) == 4; e->tier = 1; e->ER = 8; }
        else if (!strcmp(k, "hot")) ok = fscanf(f, "%d", &e->H) == 1;
        else if (!strcmp(k, "dchain")) ok = fscanf(f, "%d", &e->dch) == 1;
        else if (!strcmp(k, "dfused")) ok = fscanf(f, "%d", &e->fzB) == 1;
        else ok = 0; }
      fclose(f); if (!ok) { fprintf(stderr, "[lfm] bad %s (at '%s')\n", pth, k); return NULL; } } }
  for (int l = 0; l < e->nl; ++l) if (is_attn(l)) e->lastatt = l;
  if (e->tier) { if (getenv("LFM_HOT")) e->H = atoi(getenv("LFM_HOT")); if (e->H < 0) e->H = 0; if (e->H > 64) e->H = 64; for (int l = 0; l < NLMAX; ++l) e->Hl[l] = e->H;
    if (!getenv("LFM_HOT")) { if (getenv("LFM_HOTFILE")) snprintf(pth, sizeof pth, "%s", getenv("LFM_HOTFILE")); else snprintf(pth, sizeof pth, "%s/hot.txt", o->assets); FILE *f = fopen(pth, "r"); int l, h;   /* optional per-layer hot counts: <layer> <H> (env LFM_HOTFILE: another file) */
      if (f) { while (fscanf(f, "%d %d", &l, &h) == 2) if (l >= 0 && l < NLMAX) e->Hl[l] = h < 0 ? 0 : h > 64 ? 64 : h; fclose(f); } } }
  int gfd = open(gp, O_RDONLY); if (gfd < 0) { perror(gp); return NULL; } off_t gsz = lseek(gfd, 0, SEEK_END); e->G = mmap(NULL, gsz, PROT_READ, MAP_SHARED, gfd, 0); if (e->G == MAP_FAILED) return NULL;
  g6_dev *d = e->d = g6_open(6); if (!d) { fprintf(stderr, "[lfm] g6_open failed\n"); return NULL; }
  g6_prog *pr;
  for (int l = 0; l < e->nl; ++l) { if (e->dch && is_attn(l)) continue;   /* decode chain: attention only through apre -> segc -> apost */
    snprintf(pth, sizeof pth, "%s/sp_%c%d", o->progs, l < 2 ? 'd' : is_attn(l) ? 'a' : 'c', l);
    if (!(pr = g6_load(d, pth)) || !(e->gr[l] = is_attn(l) ? bind_attn(e, pr, pth, l) : g6_bind(d, pr, NULL))) { fprintf(stderr, "[lfm] load %s\n", pth); return NULL; } }
  const double tl0 = g6_now_ms(); e->nbk = e->dch ? NBK : load_buckets(e, o->progs, e->grb, e->gr); const double tl1 = g6_now_ms();
  e->fzk = -1; for (int k = 0; k < NBK; ++k) if (e->fzB == BKS[k]) e->fzk = k;
  if (e->dch && e->fzB && (e->fzk < 0 || (getenv("LFM_NOFUSED") && atoi(getenv("LFM_NOFUSED")) > 0))) e->fzB = 0, e->fzk = -1;
  if (e->dch && e->fzB) for (int l = 0; l < e->nl; ++l) { if (!is_attn(l)) continue;   /* fused segment-0 attention (optional: any miss -> chain only) */
      snprintf(pth, sizeof pth, "%s/b%d/sp_a%d", o->progs, e->fzB, l); char p1[720]; snprintf(p1, sizeof p1, "%s/p1.bin", pth);
      if (access(p1, R_OK) || !(pr = g6_load(d, pth)) || !(e->gfz[l] = bind_attn(e, pr, pth, l))) { fprintf(stderr, "[lfm] no fused attention %s: decode chain only\n", pth); e->fzB = 0; e->fzk = -1; memset(e->gfz, 0, sizeof e->gfz); break; } }
  snprintf(pth, sizeof pth, "%s/%s", o->progs, o->final ? o->final : "sp_f"); if (!(pr = g6_load(d, pth)) || !(e->gf = g6_bind(d, pr, NULL))) { fprintf(stderr, "[lfm] load %s\n", pth); return NULL; }
  g6_prog *pe = NULL, *pe32 = NULL; double xmb = 0; const double tl2a = g6_now_ms();
  if (e->tier) {                                          // two-tier experts packed at load time (pack24.c): slots 0..H-1 int4 (hot), H..63 int2 (cold)
    pk24_map *mh = pk24_load(xp[2]), *mc = pk24_load(xp[3]); g6_prog *ph = g6_load(d, xp[0]), *pc = g6_load(d, xp[1]); static int perm[NLMAX][64];
    if (!mh || !mc || !ph || !pc || pk24_bits(mh) != 4 || pk24_bits(mc) != 2 || memcmp(pk24_d1(mh), pk24_d1(mc), 2048)) { fprintf(stderr, "[lfm] two-tier expert programs / maps\n"); return NULL; }
    { snprintf(pth, sizeof pth, "%s/tiers.txt", o->assets); FILE *f = fopen(pth, "r"); int l, n = 0; if (!f) { perror(pth); return NULL; }
      while (fscanf(f, "%d", &l) == 1 && l >= 0 && l < NLMAX) { int seen[64] = { 0 }; for (int j = 0; j < 64; ++j) if (fscanf(f, "%d", &perm[l][j]) != 1 || perm[l][j] < 0 || perm[l][j] > 63 || seen[perm[l][j]]++) { fclose(f); fprintf(stderr, "[lfm] bad %s L%d\n", pth, l); return NULL; } ++n; }
      fclose(f); if (n != e->nl - 2) { fprintf(stderr, "[lfm] %s: %d layers\n", pth, n); return NULL; } }
    const size_t PH = pk24_p1_size(mh), PC = pk24_p1_size(mc); const int nt = getenv("LFM_PACKT") ? atoi(getenv("LFM_PACKT")) : 8; int htot = 0;
    const long pgs = sysconf(_SC_PAGESIZE);
#define PK_AHEAD(L) do { if ((L) < e->nl) for (int j = 0; j < 3; ++j) { const uintptr_t a0 = (uintptr_t)(e->G + xoff[L][j]) & ~(uintptr_t)(pgs - 1); madvise((void *)a0, (size_t)(e->G + xoff[L][j] + 64 * xst[L][j] - (const uint8_t *)a0), MADV_WILLNEED); } } while (0)
    PK_AHEAD(2);                                          /* readahead: the cold GGUF read (~8 GB of expert rows) dominated a cold load (276 s vs 100 s warm) */
    for (int l = 2; l < e->nl; ++l) {
      PK_AHEAD(l + 1);
      const int H = e->Hl[l]; htot += H; for (int j = 0; j < 64; ++j) e->rank[l][perm[l][j]] = j;
      g6_buf *bh = H ? g6_alloc(d, PH * H) : NULL, *bc = H < 64 ? g6_alloc(d, PC * (64 - H)) : NULL; if ((H && !bh) || (H < 64 && !bc)) { fprintf(stderr, "[lfm] alloc experts L%d\n", l); return NULL; }
      const uint8_t *x2 = NULL; size_t x2n = 0; const char *x2d = getenv("LFM_X2DIR");   /* trained int2 experts: <dir>/L<l>.bin (24B experiments; not published) */
      int x2z = 0;
      if (x2d && H < 64) { char xp2[700]; snprintf(xp2, sizeof xp2, "%s/L%02d.x2z", x2d, l); int fd = open(xp2, O_RDONLY); struct stat sb;
        if (fd >= 0 && !fstat(fd, &sb)) {                  /* compact: zstd(record codes XOR the phone's RTN codes), x2pack.c */
          x2n = 16 + 64 * PK24_X2_REC; uint8_t *zb = malloc((size_t)sb.st_size), *xb = malloc(x2n); size_t got = 0; ssize_t r;
          while (zb && got < (size_t)sb.st_size && (r = read(fd, zb + got, (size_t)sb.st_size - got)) > 0) got += (size_t)r; close(fd);
          if (!zb || !xb || got != (size_t)sb.st_size || ZSTD_decompress(xb, x2n, zb, got) != x2n) { fprintf(stderr, "[lfm] x2z %s\n", xp2); return NULL; }
          free(zb); x2 = xb; x2z = 1;
        } else {
        snprintf(xp2, sizeof xp2, "%s/L%02d.bin", x2d, l); fd = open(xp2, O_RDONLY);
        if (fd < 0 || fstat(fd, &sb) || (size_t)sb.st_size != 16 + 64 * PK24_X2_REC) { fprintf(stderr, "[lfm] x2 %s missing / size\n", xp2); if (fd >= 0) close(fd); return NULL; }
        x2n = (size_t)sb.st_size; x2 = mmap(NULL, x2n, PROT_READ, MAP_PRIVATE, fd, 0); close(fd); if (x2 == MAP_FAILED) return NULL; }
        uint32_t hv[2]; memcpy(hv, x2 + 8, 8);
        if (memcmp(x2, "G6X2LAY1", 8) || hv[0] != (uint32_t)l || hv[1] != 64) { fprintf(stderr, "[lfm] x2 %s header\n", xp2); return NULL; } if (!x2z) madvise((void *)x2, x2n, MADV_SEQUENTIAL); }
      pk24_job j = { e->G, xoff[l], xst[l], perm[l], H, mh, mc, bh ? bh->host : NULL, bc ? bc->host : NULL, 0, 0, PTHREAD_MUTEX_INITIALIZER, x2, x2z }; pthread_t th[16]; const int T = nt < 1 ? 1 : nt > 16 ? 16 : nt;
      for (int i = 0; i < T; ++i) pthread_create(&th[i], NULL, pk24_worker, &j); for (int i = 0; i < T; ++i) pthread_join(th[i], NULL); if (x2) { if (x2z) free((void *)x2); else munmap((void *)x2, x2n); } if (j.fail) { fprintf(stderr, "[lfm] pack experts L%d\n", l); return NULL; }
      if (bh) { g6_flush(bh); if (!(e->ge[l] = g6_bind_buf(d, ph, bh))) return NULL; g6_release_host(d, bh); }
      if (bc) { g6_flush(bc); if (!(e->gc[l] = g6_bind_buf(d, pc, bc))) return NULL; g6_release_host(d, bc); }
    }
    pk24_free(mh); pk24_free(mc); xmb = (PH * htot + PC * (64 * (e->nl - 2) - htot)) / 1e6 / (e->nl - 2);   /* mean MB per layer */
  } else {
    snprintf(pth, sizeof pth, "%s/exprot_m16_loop", kdir()); pe = g6_load(d, pth);
    if (o->pf_progs) { snprintf(pth, sizeof pth, "%s/exprot_m32_loop", o->pf_progs); pe32 = g6_load(d, pth); if (!pe32) fprintf(stderr, "[lfm] no %s: prefill experts at 16 rows/pass\n", pth); } snprintf(pth, sizeof pth, "%s/lfm2moe_expert_rot_m16.g6map", kdir());
    g6_rotmap *rm = g6_rotmap_load(pth); if (!pe || !rm) { fprintf(stderr, "[lfm] expert program / map\n"); return NULL; } const size_t ES = g6_rotmap_p1_size(rm);
    for (int l = 2; l < e->nl; ++l) {                        // all 32 experts of a layer in one buffer, packed from the GGUF's per-channel Q4_0
      g6_buf *eb = g6_alloc(d, 32 * ES); xmb = 32 * ES / 1e6; if (!eb) { fprintf(stderr, "[lfm] alloc experts L%d\n", l); return NULL; }
      for (int x = 0; x < 32; ++x)
        if (g6_pack_rot_expert_q40((char *)eb->host + (size_t)x * ES, rm, e->G + xoff[l][0] + x * xst[l][0], e->G + xoff[l][1] + x * xst[l][1], e->G + xoff[l][2] + x * xst[l][2])) return NULL;
      g6_flush(eb); if (!(e->ge[l] = g6_bind_buf(d, pe, eb))) return NULL; e->gx16[l] = e->ge[l];
      if (pe32 && !(e->gx32[l] = g6_bind_buf(d, pe32, eb))) return NULL;   /* same weight layout as the 16-row program */
      g6_release_host(d, eb);
    }
  }
  { void *g = e->ge[2] ? e->ge[2] : e->gc[2]; if (g6_in_size(g, 0) != LOOP_OS || g6_out_size(g, 0) != LOOP_OS) { fprintf(stderr, "[lfm] expert program sizes\n"); return NULL; } }
  const double tl2 = tl2a, tl3 = g6_now_ms(); double tl4 = tl3, tl5 = tl3;
  const int want = o->ctx > SEG ? o->ctx : SEG; e->nseg = (want + SEG - 1) / SEG;
  if (e->nseg > MAXSEG) { fprintf(stderr, "[lfm] ctx %d > %d\n", want, MAXSEG * SEG); return NULL; }
  if (e->nseg > 1 || e->dch) {                          // segmented attention past SEG (or the decode chain): decode programs (weights per layer, weight-free cores)
    if (!o->long_progs || e->nbk < NBK) { fprintf(stderr, "[lfm] ctx %d needs long_progs and all cache buckets\n", want); return NULL; }
    for (int l = 0; l < e->nl; ++l) if (is_attn(l)) for (int j = 0; j < 2; ++j) { snprintf(pth, sizeof pth, "%s/sp_%s%d", o->long_progs, j ? "apost" : "apre", l);
      void **slot = j ? &e->lapost[l] : &e->lapre[l]; if (!(pr = g6_load(d, pth)) || !(*slot = g6_bind(d, pr, NULL))) { fprintf(stderr, "[lfm] load %s\n", pth); return NULL; } }
    for (int k = 0; k < NBK; ++k) { snprintf(pth, sizeof pth, "%s/sp_segc_b%d", o->long_progs, BKS[k]); if (!(pr = g6_load(d, pth)) || !(e->lseg[k] = g6_bind(d, pr, NULL))) { fprintf(stderr, "[lfm] load %s\n", pth); return NULL; } }
    e->lng = 1;
  }
  e->xin = alloc_uc(d, D * 4); e->cosb = alloc_uc(d, 256); e->sinb = alloc_uc(d, 256); e->zE = alloc0(d, (size_t)e->ER * D * 4); e->zw = alloc0(d, 64);
  for (int k = 0; k < NBK; ++k) { e->maskb[k] = alloc_uc(d, 4 * BKS[k] * 4); float *mk = e->maskb[k]->host; for (int i = 0; i < 4 * BKS[k]; ++i) mk[i] = -1000.0f; }
  for (int l = 0; l < e->nl; ++l) {
    e->x2[l] = alloc0(d, D * 4);
    if (has_conv(l)) { e->cs[l][0] = alloc0(d, 2 * D * 4); e->cs[l][1] = alloc0(d, 2 * D * 4); e->csr[l] = alloc_uc(d, 2 * D * 4); }
    if (l >= 2) {
      e->ein[l] = alloc0(d, LOOP_XS); int32_t *ctl = (int32_t *)((char *)e->ein[l]->host + LOOP_CTL); ctl[16] = 4; ctl[17] = 0; ctl[18] = LOOP_ROW;
      if (e->tier) { ctl[19] = e->Hl[l]; memcpy(ctl + 64, e->rank[l], 64 * 4); e->hmb[l] = alloc0(d, 256); for (int x = 0; x < 64; ++x) ((float *)e->hmb[l]->host)[x] = e->rank[l][x] < e->Hl[l]; g6_flush(e->hmb[l]); }   /* tier caves: H, rank table; mixers: hot mask */
      g6_flush(e->ein[l]);
      e->xrv[l] = g6_view(d, e->ein[l], 0, D * 4); e->idv[l] = g6_view(d, e->ein[l], LOOP_CTL, 64);
      e->eout[l] = alloc0(d, LOOP_OS + 16 * LOOP_ROW); e->Ev[l] = g6_view(d, e->eout[l], 0, (size_t)e->ER * D * 4); e->wb[l] = alloc0(d, 64);
      if (e->tier && !(e->ecv[l] = g6_view(d, e->eout[l], 4 * LOOP_ROW, LOOP_OS + 12 * LOOP_ROW))) return NULL;   /* cold rows 4..7 (each pass writes 16 rows) */
      if (!e->xrv[l] || !e->idv[l] || !e->Ev[l]) return NULL;
    }
    if (is_attn(l)) { void *ga = e->dch ? e->lseg[2] : e->gr[l]; const int i5 = e->dch ? 1 : 5;   /* mirror sizes: fused program inputs 5..8, or the core's 1..4 */
      const size_t z5 = g6_in_size(ga, i5), z6 = g6_in_size(ga, i5 + 1), z7 = g6_in_size(ga, i5 + 2), z8 = g6_in_size(ga, i5 + 3), ns = (size_t)e->nseg;
      e->kc[l] = alloc_uc(d, ns * z5); e->ks[l] = alloc_uc(d, ns * z6); e->vc[l] = alloc_uc(d, ns * z7); e->vs[l] = alloc_uc(d, ns * z8);
      if (!e->kc[l] || !e->ks[l] || !e->vc[l] || !e->vs[l]) return NULL;
      if (e->nseg == 1) { e->kcv[l][0] = e->kc[l]; e->ksv[l][0] = e->ks[l]; e->vcv[l][0] = e->vc[l]; e->vsv[l][0] = e->vs[l]; }   /* one segment: the buffers themselves */
      else for (int g = 0; g < e->nseg; ++g) { e->kcv[l][g] = g6_view(d, e->kc[l], g * z5, z5); e->ksv[l][g] = g6_view(d, e->ks[l], g * z6, z6); e->vcv[l][g] = g6_view(d, e->vc[l], g * z7, z7); e->vsv[l][g] = g6_view(d, e->vs[l], g * z8, z8);
        if (!e->kcv[l][g] || !e->ksv[l][g] || !e->vcv[l][g] || !e->vsv[l][g]) { fprintf(stderr, "[lfm] mirror views L%d seg %d\n", l, g); return NULL; } }
      if (e->lng) { e->xa[l] = alloc0(d, D * 4); if (g6_in_size(e->lapre[l], 0) != D * 4 || g6_out_size(e->lapre[l], 1) != (size_t)KVH * 4 * HD * 4 || g6_in_size(e->lseg[2], 1) != z5 || g6_in_size(e->lseg[2], 4) != z8) { fprintf(stderr, "[lfm] long program sizes L%d\n", l); return NULL; } }
      e->kn[l] = alloc0(d, KVH * HD * 4); e->vn[l] = alloc0(d, KVH * HD * 4); e->v8[l] = z7 == (size_t)KVH * SEG * HD; e->k8[l] = z5 == (size_t)KVH * SEG * HD;
      if ((!e->k8[l] && z5 != (size_t)KVH * SEG * HD / 2) || (!e->v8[l] && z7 != (size_t)KVH * SEG * HD / 2) || z6 != (size_t)KVH * SEG * 4 || z8 != z6) { fprintf(stderr, "[lfm] layer %d: these programs keep the attention cache in a format this engine cannot write (K %zu, V %zu bytes)\n", l, z5, z7); return NULL; }
      if (e->gfz[l] && (g6_in_size(e->gfz[l], 5) != z5 || g6_in_size(e->gfz[l], 6) != z6 || g6_in_size(e->gfz[l], 7) != z7 || g6_in_size(e->gfz[l], 8) != z8 || g6_in_size(e->gfz[l], 9) != (size_t)4 * e->fzB * 4)) { fprintf(stderr, "[lfm] fused attention sizes L%d\n", l); return NULL; }
      if (!e->dch) for (int k = 0; k < e->nbk; ++k) if (g6_in_size(e->grb[k][l], 5) != (size_t)KVH * SEG * HD || g6_in_size(e->grb[k][l], 9) != (size_t)4 * BKS[k] * 4) { fprintf(stderr, "[lfm] attn sizes L%d bucket %d\n", l, BKS[k]); return NULL; } }
  }
  e->lg = alloc0(d, NV * 4); e->nid = alloc0(d, 64); e->logits = malloc(NV * 4); e->ctx = e->lng ? want : BKS[e->nbk - 1]; e->hist = calloc((size_t)e->ctx + 1, sizeof(int32_t));
  if (e->lng) { const size_t cq = (size_t)KVH * 4 * HD * 4, cs1 = (size_t)KVH * 4 * 4; e->qa = alloc0(d, cq); e->mfull = alloc_uc(d, (size_t)4 * SEG * 4);   /* all cells open */
    for (int j = 0; j < 2; ++j) { e->co[j] = alloc0(d, cq); e->cm[j] = alloc0(d, cs1); e->cl[j] = alloc0(d, cs1); if (!e->co[j] || !e->cm[j] || !e->cl[j]) return NULL; }
    if (!e->qa || !e->mfull || g6_in_size(e->lseg[2], 5) != (size_t)4 * SEG * 4 || g6_in_size(e->lseg[2], 0) != cq || g6_out_size(e->lseg[2], 0) != cq) { fprintf(stderr, "[lfm] long decode buffers / core sizes\n"); return NULL; } }
  for (int i = 0; i < NSNAP; ++i) { e->snaps[i].pos = -1; e->snaps[i].data = malloc((size_t)e->nl * 2 * D * 4); }
  for (int l = 0; l < e->nl; ++l) if (has_conv(l)) e->cur[l] = e->csr[l];   // csr = zero state
  if (o->pf_progs) {
    e->pfch = e->dch || o->pf_chain || (getenv("LFM_PF_CHAIN") && atoi(getenv("LFM_PF_CHAIN")) > 0);   /* decode-chain models have no fused attention programs */
    if (e->pfch && !o->long_pf_progs) { fprintf(stderr, "[lfm] pf_chain needs long_pf_progs\n"); return NULL; }
    for (int l = 0; l < e->nl; ++l) { if (e->pfch && is_attn(l)) { e->pg[l] = NULL; continue; }   /* chain mode: no fused attention programs (~1.1 GB of scratch + weights) */
      snprintf(pth, sizeof pth, "%s/sp_%c%d", o->pf_progs, l < 2 ? 'd' : is_attn(l) ? 'a' : 'c', l);
      if (!(pr = g6_load(d, pth)) || !(e->pg[l] = is_attn(l) ? bind_attn(e, pr, pth, l) : g6_bind(d, pr, NULL))) { fprintf(stderr, "[lfm] load %s\n", pth); return NULL; } }
    tl4 = g6_now_ms(); { const int nbp = e->pfch ? NBK : load_buckets(e, o->pf_progs, e->pgb, e->pg); if (nbp < e->nbk) e->nbk = nbp; if (!e->lng) e->ctx = BKS[e->nbk - 1]; } tl5 = g6_now_ms();
    if (e->lng || e->pfch) {                             // long prefill programs (chunks at >= SEG; every chunk in chain mode)
      if (!o->long_pf_progs || e->nbk < NBK) { fprintf(stderr, "[lfm] ctx %d needs long_pf_progs and all prefill buckets\n", want); return NULL; }
      for (int l = 0; l < e->nl; ++l) if (is_attn(l)) for (int j = 0; j < 2; ++j) { snprintf(pth, sizeof pth, "%s/sp_%s%d", o->long_pf_progs, j ? "apost" : "apre", l);
        void **slot = j ? &e->lpapost[l] : &e->lpapre[l]; if (!(pr = g6_load(d, pth)) || !(*slot = g6_bind(d, pr, NULL))) { fprintf(stderr, "[lfm] load %s\n", pth); return NULL; } }
      for (int k = 0; k < NBK; ++k) { snprintf(pth, sizeof pth, "%s/sp_segc_b%d", o->long_pf_progs, BKS[k]); if (!(pr = g6_load(d, pth)) || !(e->lpseg[k] = g6_bind(d, pr, NULL))) { fprintf(stderr, "[lfm] load %s\n", pth); return NULL; } }
      e->lngp = 1;
    }
    const int PM = e->PM = (int)(g6_in_size(e->pg[0], 0) / (D * 4)), GC = e->GC = o->pf_group > 0 && o->pf_group <= 8 ? o->pf_group : 8;
    e->NBLK = (4 * PM * GC + 15) / 16 + (e->tier ? 64 : 32); e->NCMAX = (e->NBLK + 15) / 16;   /* 16-row blocks: the most blocks / calls */
    if (pe32 && g6_in_size(e->gx32[2], 0) != 32 * 0x2000) { fprintf(stderr, "[lfm] exprot_m32_loop input size %zu\n", g6_in_size(e->gx32[2], 0)); return NULL; }
    { const size_t nc32 = (size_t)(((4 * PM * GC + 31) / 32 + 32 + 15) / 16), a16 = (size_t)e->NCMAX * 16 * (16 * 0x2000 + 0x1000), a32 = nc32 * 16 * (32 * 0x2000 + 0x1000);
      e->PINSZ = a16 > a32 ? a16 : a32; e->POUTSZ = (size_t)e->NCMAX * 16 * 16 * 0x2000 > nc32 * 16 * 32 * 0x2000 ? (size_t)e->NCMAX * 16 * 16 * 0x2000 : nc32 * 16 * 32 * 0x2000; }
    for (int k = 0; k < e->nbk; ++k) if (g6_in_size(e->pfch ? e->lpseg[k] : e->pgb[k][2], e->pfch ? 5 : 7) != (size_t)4 * PM * BKS[k] * 4) { fprintf(stderr, "[lfm] prefill attn mask size, bucket %d\n", BKS[k]); return NULL; }
    if ( g6_in_size(e->pg[3], 2) != (size_t)2 * (PM + 2) * 4 || e->NCMAX > 64) { fprintf(stderr, "[lfm] prefill program sizes (M %d)\n", PM); return NULL; }
    for (int c = 0; c < GC; ++c) {
      e->pxa[c] = alloc_uc(d, (size_t)PM * D * 4); e->pxo[c][0] = alloc0(d, (size_t)PM * D * 4); e->pxo[c][1] = alloc0(d, (size_t)PM * D * 4);
      e->px2[c] = alloc0(d, (size_t)PM * D * 4); e->pxr[c] = alloc0(d, (size_t)PM * D * 4); e->pid[c] = alloc0(d, PM * 16); e->pw[c] = alloc0(d, PM * 16);
      e->pkn[c] = alloc0(d, (size_t)PM * KVH * HD * 4); e->pvn[c] = alloc0(d, (size_t)PM * KVH * HD * 4);
      e->psel[c] = alloc_uc(d, 2 * (PM + 2) * 4); e->pcos[c] = alloc_uc(d, PM * 256); e->psin[c] = alloc_uc(d, PM * 256);
      for (int k = 0; k < e->nbk; ++k) { if (!(e->pmaskb[k][c] = alloc_uc(d, (size_t)4 * PM * BKS[k] * 4))) return NULL; float *pm = e->pmaskb[k][c]->host; for (size_t i = 0; i < (size_t)4 * PM * BKS[k]; ++i) pm[i] = -1000.0f; e->mlastb[k][c] = 0; }
      if (!e->pvn[c]) return NULL; }
    e->pfin = alloc_uc(d, D * 4); e->pein = alloc_uc(d, e->PINSZ); e->peout = alloc0(d, e->POUTSZ);
    if (e->lngp) { const size_t RR = 4 * (size_t)PM, cq = (size_t)KVH * RR * HD * 4, cs1 = (size_t)KVH * RR * 4; e->pq = alloc0(d, cq); e->pmfull = alloc_uc(d, RR * SEG * 4);
      for (int j = 0; j < 2; ++j) { e->pco[j] = alloc0(d, cq); e->pcm[j] = alloc0(d, cs1); e->pcl[j] = alloc0(d, cs1); if (!e->pco[j] || !e->pcm[j] || !e->pcl[j]) return NULL; }
      if (!e->pq || !e->pmfull || g6_in_size(e->lpseg[2], 0) != cq || g6_in_size(e->lpseg[2], 5) != RR * SEG * 4 || g6_out_size(e->lpapre[2], 0) != cq || g6_in_size(e->lpapost[2], 0) != (size_t)PM * D * 4) { fprintf(stderr, "[lfm] long prefill buffers / program sizes\n"); return NULL; } }
    if (!e->pein || !e->peout) return NULL;
    if (lfm_set_pb(e, pe32 && !(getenv("LFM_PB") && atoi(getenv("LFM_PB")) == 16) ? 32 : 16)) return NULL;
    e->slot = malloc(sizeof(int) * PM * GC * 4); e->bexp = malloc(sizeof(int) * ((size_t)e->NCMAX * 16 + e->NBLK));   /* up to NCALL * PPC blocks (two-tier: cold blocks from the top) */
    for (int l = 0; l < e->nl; ++l) if (has_conv(l)) for (int b = 0; b < 2; ++b) for (int c = 0; c < GC; ++c) if (!(e->pcs[l][b][c] = alloc0(d, 2 * D * 4))) return NULL;
    e->nasn = e->ctx <= SEG ? e->ctx / PM : SEG / PM + (e->ctx - SEG) / ASN_FAR; e->asn = calloc(e->nasn, sizeof(snap)); for (int i = 0; i < e->nasn; ++i) e->asn[i].pos = -1;   /* data on first use */
  }
  if (getenv("LFM_LOADPROF")) fprintf(stderr, "[lfm] load phases ms: decode programs %.0f, decode buckets %.0f, (head + expert program) %.0f, experts pack %.0f, prefill programs %.0f, prefill buckets %.0f, rest %.0f\n",
    tl0 - e->tstart, tl1 - tl0, tl2 - tl1, tl3 - tl2, tl4 - tl3, tl5 - tl4, g6_now_ms() - tl5);
  fprintf(stderr, "[lfm] loaded in %.0f ms (experts %.1f MB/layer, prefill %s M %d x %d, transport %s)\n", g6_now_ms() - e->tstart, xmb,
          o->pf_progs ? "on" : "off", e->PM, e->GC, g6_transport(d) ? "Tachyon" : "direct");
  return e;
}
int lfm_ctx_max(const lfm_engine *e) { return e->ctx; }
void lfm_wake(lfm_engine *e, int on) { g6_wake(e->d, on); }
int lfm_n_past(const lfm_engine *e) { return e->n_past; }
const int32_t *lfm_history(const lfm_engine *e) { return e->hist; }
int lfm_n_vocab(const lfm_engine *e) { (void)e; return NV; }
lfm_stats lfm_last_stats(const lfm_engine *e) { return e->st; }
void lfm_debug_clear_kv(lfm_engine *e) {                // TEST: zero the KV mirrors (to tell masking leaks from other state)
  for (int l = 0; l < e->nl; ++l) if (is_attn(l)) { memset(e->kc[l]->host, 0, e->kc[l]->size); memset(e->ks[l]->host, 0, e->ks[l]->size); memset(e->vc[l]->host, 0, e->vc[l]->size); memset(e->vs[l]->host, 0, e->vs[l]->size); }
  __sync_synchronize();
}
int lfm_debug_cp(const lfm_engine *e) { return e->canon; }   // (was the conv parity; now the canonical frontier)
void lfm_debug_set_group(lfm_engine *e, int g) { if (g >= 1 && g <= 8) e->GC = g; }   // TEST: chunks per expert pass (<= the allocated group)

static int decode_step(lfm_engine *e, int tok, int head) {   // one token at position n_past through the 47-call chain
  g6_dev *d = e->d; const int pos = e->n_past, sg = pos / SEG, lc = pos % SEG, kb = bucket_of(e, sg ? lc : pos); void *rq[4 * NLMAX + 12 * (MAXSEG + 3)]; g6_buf *nx[NLMAX] = { 0 }; for (int l = 0; l < e->nl; ++l) if (has_conv(l)) nx[l] = cs_next(e, l); int nr = 0; float cr[64], sr[64];
  embed_row(e, tok, e->xin->host); rope_row(e, pos, cr, sr); memcpy(e->cosb->host, cr, 256); memcpy(e->sinb->host, sr, 256); __sync_synchronize();
  g6_chain_begin(d);   /* without root the whole token goes out as one service graph */
  { g6_buf *i0[2] = { e->xin, e->cur[0] }, *o0[2] = { e->x2[0], nx[0] }; rq[nr++] = g6_submit(d, e->gr[0], i0, 2, o0, 2); }
  { g6_buf *i1[2] = { e->x2[0], e->cur[1] }, *o1[2] = { e->x2[1], nx[1] }; rq[nr++] = g6_submit(d, e->gr[1], i1, 2, o1, 2); }
  for (int l = 2; l < e->nl; ++l) {
    g6_buf *E = l == 2 ? e->zE : e->Ev[l - 1], *wp = l == 2 ? e->zw : e->wb[l - 1];
    if (is_attn(l) && (sg || FORCE_LONG || (e->dch && !e->gfz[l]))) {              // past the first segment: apre -> segc x (old segments, current segment) -> apost
      g6_buf *ip[5] = { e->x2[l - 1], E, wp, e->cosb, e->sinb }, *op[7] = { e->xa[l], e->qa, e->co[0], e->cm[0], e->cl[0], e->kn[l], e->vn[l] }; rq[nr++] = g6_submit(d, e->lapre[l], ip, 5, op, 7);
      int cc = 0;                                        /* carry in co/cm/cl[cc] */
      for (int g = 0; g <= sg; ++g) { if (g == sg && lc == 0) break; const int k = g < sg ? NBK - 1 : kb;
        g6_buf *is[9] = { e->qa, e->kcv[l][g], e->ksv[l][g], e->vcv[l][g], e->vsv[l][g], g < sg ? e->mfull : e->maskb[k], e->co[cc], e->cm[cc], e->cl[cc] }, *os[3] = { e->co[cc ^ 1], e->cm[cc ^ 1], e->cl[cc ^ 1] };
        rq[nr++] = g6_submit(d, e->lseg[k], is, 9, os, 3); cc ^= 1; }
      g6_buf *ia[3] = { e->xa[l], e->co[cc], e->hmb[l] }, *oa[4] = { e->x2[l], e->xrv[l], e->idv[l], e->wb[l] }; rq[nr++] = g6_submit(d, e->lapost[l], ia, e->tier ? 3 : 2, oa, 4); e->dbo = e->co[cc]; e->dbpos = pos; }   /* carried o is normalized */
    else if (is_attn(l)) { g6_buf *in[11] = { e->x2[l - 1], E, wp, e->cosb, e->sinb, e->kcv[l][0], e->ksv[l][0], e->vcv[l][0], e->vsv[l][0], e->dch ? e->maskb[e->fzk] : e->maskb[kb], e->hmb[l] }, *ou[6] = { e->x2[l], e->xrv[l], e->idv[l], e->wb[l], e->kn[l], e->vn[l] };
      rq[nr++] = g6_submit(d, e->dch ? e->gfz[l] : e->grb[kb][l], in, e->tier ? 11 : 10, ou, 6); }   /* (dch: the one fused bucket, mask fzk; tier: + hot mask) */
    else { g6_buf *in[5] = { e->x2[l - 1], E, wp, e->cur[l], e->hmb[l] }, *ou[5] = { e->x2[l], e->xrv[l], e->idv[l], e->wb[l], nx[l] }; rq[nr++] = g6_submit(d, e->gr[l], in, e->tier ? 5 : 4, ou, 5); }
    g6_buf *ei[1] = { e->ein[l] }, *eo[1] = { e->eout[l] }, *ec[1] = { e->ecv[l] };
    if (e->ge[l]) rq[nr++] = g6_submit(d, e->ge[l], ei, 1, eo, 1);   /* (two-tier: hot experts -> rows 0..3, then cold -> rows 4..7) */
    if (e->gc[l]) rq[nr++] = g6_submit(d, e->gc[l], ei, 1, ec, 1);
  }
  if (head) { g6_buf *fi[3] = { e->x2[e->nl - 1], e->Ev[e->nl - 1], e->wb[e->nl - 1] }, *fo[2] = { e->lg, e->nid }; rq[nr++] = g6_submit(d, e->gf, fi, 3, fo, 2); }
  if (g6_chain_end(d)) { fprintf(stderr, "[lfm] chain failed at pos %d\n", pos); return -1; }
  for (int i = 0; i < nr; ++i) if (!rq[i] || g6_wait(rq[i])) { fprintf(stderr, "[lfm] call %d failed at pos %d\n", i, pos); return -1; }
  for (int l = 2; l < e->nl; ++l) if (is_attn(l)) { civac(e->kn[l]->host, KVH * HD * 4); civac(e->vn[l]->host, KVH * HD * 4); kv_write(e, l, e->kn[l]->host, e->vn[l]->host, pos); }
  if (lc == SEG - 1) mask_local(e, 0);                   /* the next token starts a new segment */
  else for (int k = 0; k < e->nbk; ++k) if (lc < BKS[k]) { float *mk = e->maskb[k]->host; for (int r = 0; r < 4; ++r) mk[r * BKS[k] + lc] = 0; }
  for (int l = 0; l < e->nl; ++l) if (has_conv(l)) e->cur[l] = nx[l];
  e->hist[pos] = tok; e->n_past = pos + 1; return 0;
}

typedef struct { lfm_engine *e; int c, PB; const float *X2, *W4; const char *EO; float *XN; int t0; } comb_arg;
static void comb_rows(void *arg, int a, int b) {        /* x = x2 + sum_k w_k e_k for rows t0+a .. t0+b-1 of chunk c; expert rows cache-invalidated before reading */
  const comb_arg *A = arg; lfm_engine *e = A->e; const int c = A->c, PB = A->PB, PM = e->PM; const float *X2 = A->X2, *W4 = A->W4; const char *EO = A->EO; float *XN = A->XN;
  for (int t = A->t0 + a; t < A->t0 + b; ++t) {
    const float *ex[4]; for (int k = 0; k < 4; ++k) { const int sl = e->slot[(c * PM + t) * 4 + k]; ex[k] = (const float *)(EO + (size_t)(sl / PB) * e->POS + (size_t)(sl % PB) * LOOP_ROW); civac(ex[k], LOOP_ROW); }
    float *dst = XN ? XN + (size_t)t * D : e->pfin->host; const float iw = 1.0f / (W4[t * 4] + W4[t * 4 + 1] + W4[t * 4 + 2] + W4[t * 4 + 3]);   /* p[idx] unnormalized */
    const float32x4_t w0 = vdupq_n_f32(W4[t * 4] * iw), w1 = vdupq_n_f32(W4[t * 4 + 1] * iw), w2 = vdupq_n_f32(W4[t * 4 + 2] * iw), w3 = vdupq_n_f32(W4[t * 4 + 3] * iw); const float *xr2 = X2 + (size_t)t * D;
    for (int i = 0; i < D; i += 4) { float32x4_t v = vld1q_f32(xr2 + i); v = vfmaq_f32(v, w0, vld1q_f32(ex[0] + i)); v = vfmaq_f32(v, w1, vld1q_f32(ex[1] + i)); v = vfmaq_f32(v, w2, vld1q_f32(ex[2] + i)); v = vfmaq_f32(v, w3, vld1q_f32(ex[3] + i)); vst1q_f32(dst + i, v); } }
  __asm__ volatile("dsb sy" ::: "memory");   /* uncached NPU-input stores complete before this thread reports done */
}
typedef struct { int bk; const int *P0, *VV, *KB; void *rq[8]; int done[8]; void *rl[8][MAXSEG + 2]; int nrl[8]; } mixq;   /* rl: a long-path chunk's apre + segc requests (rq = its apost) */   /* KB: each chunk's cache bucket */   /* the current mixer layer's per-chunk requests */
static int mix_wait(lfm_engine *e, mixq *q, int l, int c) {   /* wait chunk c's mixer; attention: write its K/V rows into the mirror */
  if (q->done[c]) return 0; const double t0 = g6_now_ms();
  for (int i = 0; i < q->nrl[c]; ++i) if (wait_req(e, q->rl[c][i], 2)) { fprintf(stderr, "[lfm] prefill long attention call %d failed (layer %d chunk %d)\n", i, l, c); return -1; }
  q->nrl[c] = 0;
  if (!q->rq[c] || wait_req(e, q->rq[c], is_attn(l) ? 2 : 1)) { fprintf(stderr, "[lfm] prefill mixer call failed (layer %d chunk %d)\n", l, c); return -1; }
  e->st.mixw_ms += g6_now_ms() - t0; q->done[c] = 1;
  if (is_attn(l)) { const double tk = g6_now_ms(); const int V = q->VV[c]; civac(e->pkn[c]->host, (size_t)V * KVH * HD * 4); civac(e->pvn[c]->host, (size_t)V * KVH * HD * 4);
    for (int t = 0; t < V; ++t) kv_write(e, l, (const float *)e->pkn[c]->host + (size_t)t * KVH * HD, (const float *)e->pvn[c]->host + (size_t)t * KVH * HD, q->P0[c] + t);
    __sync_synchronize(); e->st.kvw_ms += g6_now_ms() - tk; }
  return 0;
}
static int mix_submit(lfm_engine *e, mixq *q, int l, int c) {   /* layer l's mixer for chunk c (input: dense output at l == 2, else pxa[c]) */
  g6_buf *xl = l == 2 ? e->pxo[c][1] : e->pxa[c]; q->nrl[c] = 0;
  if (is_attn(l)) { if (c > 0 && mix_wait(e, q, l, c - 1)) return -1;   /* chunk c attends to chunks < c: their K/V first */
    const int p0 = q->P0[c], sg = p0 / SEG, lp = p0 % SEG;
    if (sg || FORCE_LONG || e->pfch) {                  // past the first segment (or chain mode): apre -> segc x (old segments, current segment) -> apost
      int nl = 0, cc = 0; g6_buf *ip[3] = { xl, e->pcos[c], e->psin[c] }, *op[6] = { e->pq, e->pco[0], e->pcm[0], e->pcl[0], e->pkn[c], e->pvn[c] };
      q->rl[c][nl++] = g6_submit(e->d, e->lpapre[l], ip, 3, op, 6);
      for (int g = 0; g <= sg; ++g) { if (g == sg && lp == 0) break; const int k = g < sg ? NBK - 1 : q->KB[c];
        g6_buf *is[9] = { e->pq, e->kcv[l][g], e->ksv[l][g], e->vcv[l][g], e->vsv[l][g], g < sg ? e->pmfull : e->pmaskb[k][c], e->pco[cc], e->pcm[cc], e->pcl[cc] }, *os[3] = { e->pco[cc ^ 1], e->pcm[cc ^ 1], e->pcl[cc ^ 1] };
        q->rl[c][nl++] = g6_submit(e->d, e->lpseg[k], is, 9, os, 3); cc ^= 1; }
      q->nrl[c] = nl; for (int i = 0; i < nl; ++i) if (!q->rl[c][i]) return -1;
      g6_buf *ia[2] = { xl, e->pco[cc] }, *oa[4] = { e->px2[c], e->pxr[c], e->pid[c], e->pw[c] }; q->rq[c] = g6_submit(e->d, e->lpapost[l], ia, 2, oa, 4); e->dbpo = e->pco[cc]; e->dbp0 = p0; e->dbV = q->VV[c];
    } else {
      g6_buf *in[8] = { xl, e->pcos[c], e->psin[c], e->kcv[l][0], e->ksv[l][0], e->vcv[l][0], e->vsv[l][0], e->pmaskb[q->KB[c]][c] }, *ou[6] = { e->px2[c], e->pxr[c], e->pid[c], e->pw[c], e->pkn[c], e->pvn[c] };
      q->rq[c] = g6_submit(e->d, e->pgb[q->KB[c]][l], in, 8, ou, 6); } }
  else { g6_buf *in[3] = { xl, c == 0 ? e->cur[l] : e->pcs[l][q->bk][c - 1], e->psel[c] }, *ou[5] = { e->px2[c], e->pxr[c], e->pid[c], e->pw[c], e->pcs[l][q->bk][c] };
    q->rq[c] = g6_submit(e->d, e->pg[l], in, 3, ou, 5); }
  q->done[c] = 0; return q->rq[c] ? 0 : -1;
}
static int mix_finish(lfm_engine *e, mixq *q, int l, int c) {   /* chunk c's mixer outputs readable by the host */
  if (mix_wait(e, q, l, c)) return -1; const int V = q->VV[c], PM = e->PM;
  civac(e->px2[c]->host, (size_t)V * D * 4); civac(e->pxr[c]->host, (size_t)V * D * 4); civac(e->pid[c]->host, PM * 16); civac(e->pw[c]->host, PM * 16); return 0;
}
static int prefill_(lfm_engine *e, const int32_t *ids, int n, int *cst);
static int prefill(lfm_engine *e, const int32_t *ids, int n) {   // ids at positions n_past.. in chunks cut at multiples of PM, groups of GC chunks (layer-major)
  int *cst = malloc(sizeof(int) * ((size_t)n / (e->PM ? e->PM : 1) + 3)); if (!cst) return -1; const int rc = prefill_(e, ids, n, cst); free(cst); return rc;
}
static int prefill_(lfm_engine *e, const int32_t *ids, int n, int *cst) {
  g6_dev *d = e->d; const int PM = e->PM, GC = e->GC, P = e->n_past, PB = e->PB; void *rq[64]; e->st.exp_ms = e->st.mixw_ms = e->st.gat_ms = e->st.comb_ms = e->st.npu_ms = e->st.kvw_ms = 0; e->st.ct = e->pool ? e->pool->nt : 1; memset(e->st.tpu_c, 0, sizeof e->st.tpu_c); memset(e->st.ovh_c, 0, sizeof e->st.ovh_c); memset(e->st.n_c, 0, sizeof e->st.n_c); e->st.exp_passes = e->st.exp_rows = 0; e->st.pb = PB; int nall = 0;
  for (int p = P; p < P + n; p = (p / PM + 1) * PM) cst[nall++] = p; cst[nall] = P + n;
  for (int g0 = 0; g0 < nall; g0 += GC) {
    int NCK = 0, P0[8], VV[8], KB[8]; for (int c = 0; c < GC && g0 + c < nall; ++c, ++NCK) { P0[c] = cst[g0 + c]; VV[c] = (cst[g0 + c + 1] < (P0[c] / PM + 1) * PM ? cst[g0 + c + 1] : (P0[c] / PM + 1) * PM) - P0[c]; }
    const int lastg = g0 + GC >= nall, bk = e->pbank ^= 1;   // conv outputs of this group: pcs[l][bk][c] (cur[l] is never in bank bk)
    for (int c = 0; c < NCK; ++c) {                     // per chunk: embeddings (L0 input), RoPE rows, conv-state selector, cache mask
      const int p0 = P0[c], V = VV[c], lp = p0 % SEG; float *X = e->pxa[c]->host, *CO = e->pcos[c]->host, *SI = e->psin[c]->host, *SL = e->psel[c]->host; const int kb = bucket_of(e, lp), BB = BKS[kb]; float *pm = e->pmaskb[kb][c]->host; KB[c] = kb;   /* cells of the chunk's segment before it */
      for (int t = 0; t < PM; ++t) { const int tt = t < V ? t : V - 1; embed_row(e, ids[p0 - P + tt], X + (size_t)t * D); rope_row(e, p0 + tt, CO + t * 64, SI + t * 64); }
      memset(SL, 0, 2 * (PM + 2) * 4); SL[V] = 1; SL[PM + 2 + V + 1] = 1;
      int *ml = &e->mlastb[kb][c];
      if (lp >= *ml) { for (int r = 0; r < 4 * PM; ++r) for (int j = *ml; j < lp; ++j) pm[(size_t)r * BB + j] = 0; }
      else { for (int r = 0; r < 4 * PM; ++r) for (int j = lp; j < *ml; ++j) pm[(size_t)r * BB + j] = -1000.0f; }
      *ml = lp;
    }
    __sync_synchronize();
    int nr = 0;
    for (int l = 0; l < 2; ++l) for (int c = 0; c < NCK; ++c) {
      g6_buf *i0[3] = { l == 0 ? e->pxa[c] : e->pxo[c][0], c == 0 ? e->cur[l] : e->pcs[l][bk][c - 1], e->psel[c] }, *o0[2] = { e->pxo[c][l], e->pcs[l][bk][c] }; rq[nr++] = g6_submit(d, e->pg[l], i0, 3, o0, 2); }
    for (int i = 0; i < nr; ++i) if (!rq[i] || wait_req(e, rq[i], 0)) { fprintf(stderr, "[lfm] prefill dense call failed\n"); return -1; }
    nr = 0;   /* (g6_wait frees each request) */
    // Pipeline: layer l+1's mixer for chunk c is submitted right after chunk c's combine of layer l (the NPU runs it while the host
    // combines chunk c+1), and chunk c's rows are grouped into expert blocks as soon as its mixer finishes. The NPU runs requests in
    // submission order (the conv-state chain relies on it); attention chunk c needs chunks < c in the KV mirror first.
    mixq q = { .bk = bk, .P0 = P0, .VV = VV, .KB = KB }; for (int c = 0; c < NCK; ++c) if (mix_submit(e, &q, 2, c)) return -1;
    for (int l = 2; l < e->nl; ++l) {
      const int NE = e->tier ? 64 : 32, TOP = e->NCALL * e->PPC; int cnt[64] = { 0 }, open[64], ofil[64], nb = 0, nbc = 0; for (int x = 0; x < NE; ++x) open[x] = -1;   /* nbc: cold blocks, numbered down from TOP - 1 */
      char *EI = e->pein->host;
      for (int c = 0; c < NCK; ++c) { if (mix_finish(e, &q, l, c)) return -1;
        const double tg = g6_now_ms(); const int32_t *I = e->pid[c]->host; const float *XR = e->pxr[c]->host;
        for (int t = 0; t < VV[c]; ++t) for (int k = 0; k < 4; ++k) { const int x = I[t * 4 + k]; if (x < 0 || x >= NE) { fprintf(stderr, "[lfm] bad expert id %d (layer %d)\n", x, l); return -1; }
          if (open[x] < 0 || ofil[x] == PB) { const int bk = !e->tier || e->rank[l][x] < e->Hl[l] ? nb++ : TOP - 1 - nbc++; if (nb + nbc > TOP) { fprintf(stderr, "[lfm] expert blocks overflow (layer %d)\n", l); return -1; }
            open[x] = bk; e->bexp[bk] = x; ofil[x] = 0; }   /* one open block per expert, filled in arrival order (two-tier: hot up from 0, cold down from TOP - 1) */
          const int sl = open[x] * PB + ofil[x]++; e->slot[(c * PM + t) * 4 + k] = sl; cnt[x]++;
          memcpy(EI + (size_t)(sl / PB) * e->PXS + (size_t)(sl % PB) * LOOP_ROW, XR + (size_t)t * D, LOOP_ROW); }
        e->st.gat_ms += g6_now_ms() - tg; }
      const int PPC = e->PPC, nc = (nb + PPC - 1) / PPC;
      const int c0 = e->tier ? (TOP - nbc) / PPC : nc;   /* two-tier: hot calls [0, nc), cold calls [c0, NCALL); one call may hold both */
      if (!e->tier) for (int c3 = 0; c3 < nc; ++c3) { int32_t *ct = (int32_t *)(EI + (size_t)c3 * PPC * e->PXS + e->PCTL); const int nn = nb - PPC * c3 < PPC ? nb - PPC * c3 : PPC;
        for (int j = 0; j < nn; ++j) ct[e->IDXO + j] = e->bexp[PPC * c3 + j]; ct[16] = nn; ct[17] = (int32_t)e->PXS; ct[18] = (int32_t)e->POS; }
      else for (int c3 = 0; c3 < e->NCALL; ++c3) { if (c3 >= nc && c3 < c0) continue; int32_t *ct = (int32_t *)(EI + (size_t)c3 * PPC * e->PXS + e->PCTL); const int hasc = nbc && (c3 + 1) * PPC > TOP - nbc;
        for (int j = 0; j < PPC; ++j) { const int b = PPC * c3 + j; ct[j] = b < nb || b >= TOP - nbc ? e->bexp[b] : -1; }   /* expert ids, -1 = empty: each tier cave skips the other tier and empties */
        ct[16] = hasc ? PPC : nb - PPC * c3 < PPC ? nb - PPC * c3 : PPC; ct[17] = (int32_t)e->PXS; ct[18] = (int32_t)e->POS; ct[19] = e->Hl[l]; memcpy(ct + 64, e->rank[l], 64 * 4); }   /* ids; the caves map them through the layer's rank table */
      __sync_synchronize();
      const double tx = g6_now_ms(); e->st.exp_passes += nb + nbc; for (int x = 0; x < NE; ++x) e->st.exp_rows += cnt[x];
      if (!e->tier) for (int c3 = 0; c3 < nc; ++c3) { g6_buf *ei[1] = { e->piv[c3] }, *eo[1] = { e->pov[c3] }; rq[nr++] = g6_submit(d, e->gp[l], ei, 1, eo, 1); }
      else for (int c3 = 0; c3 < e->NCALL; ++c3) { g6_buf *ei[1] = { e->piv[c3] }, *eo[1] = { e->pov[c3] };
        if (c3 < nc) rq[nr++] = g6_submit(d, e->ge[l], ei, 1, eo, 1); if (nbc && (c3 + 1) * PPC > TOP - nbc) rq[nr++] = g6_submit(d, e->gc[l], ei, 1, eo, 1); }
      for (int i = 0; i < nr; ++i) if (!rq[i] || wait_req(e, rq[i], 3)) { fprintf(stderr, "[lfm] prefill expert call failed (layer %d)\n", l); return -1; }
      e->st.exp_ms += g6_now_ms() - tx;
      nr = 0;
      const char *EO = e->peout->host;
      for (int c = 0; c < NCK; ++c) { const int V = VV[c], lastrow = l == e->nl - 1; const float *X2 = e->px2[c]->host, *W4 = e->pw[c]->host; float *XN = lastrow ? NULL : e->pxa[c]->host;
        if (lastrow && !(lastg && c == NCK - 1)) continue;   /* last layer: only the batch's last row (for the head) */
        const double tc = g6_now_ms(); comb_arg ca = { e, c, PB, X2, W4, EO, XN, lastrow ? V - 1 : 0 };
        pool_run(e->pool, comb_rows, &ca, V - ca.t0);
        if (XN) for (int t = V; t < PM; ++t) memcpy(XN + (size_t)t * D, XN + (size_t)(V - 1) * D, D * 4);
        e->st.comb_ms += g6_now_ms() - tc;
        if (l + 1 < e->nl) { __sync_synchronize(); if (mix_submit(e, &q, l + 1, c)) return -1; } }
      __sync_synchronize();
    }
    for (int l = 0; l < e->nl; ++l) if (has_conv(l)) e->cur[l] = e->pcs[l][bk][NCK - 1];
    for (int c = 0; c < NCK; ++c) if (VV[c] == PM && P0[c] == e->canon && P0[c] + PM <= e->ctx) {   // full aligned chunk on the canonical run
      e->canon += PM; const int k = asn_slot(e, e->canon); if (k < 0) continue;   // asn[asn_slot(b)] = conv state at boundary b
      snap *a = &e->asn[k]; if (!a->data && !(a->data = malloc((size_t)e->nl * 2 * D * 4))) continue;
      for (int l = 0; l < e->nl; ++l) if (has_conv(l)) { civac(e->pcs[l][bk][c]->host, 2 * D * 4); memcpy(a->data + (size_t)l * 2 * D, e->pcs[l][bk][c]->host, 2 * D * 4); }
      a->pos = e->canon; a->ce = 1; }
    if (lastg) { g6_buf *fi[3] = { e->pfin, e->zE, e->zw }, *fo[2] = { e->lg, e->nid }; void *r = g6_submit(d, e->gf, fi, 3, fo, 2); if (!r || g6_wait(r)) { fprintf(stderr, "[lfm] prefill final failed\n"); return -1; } }
  }
  mask_from(e, P + n);                                   /* decode masks: the next token's segment cells */
  memcpy(e->hist + P, ids, sizeof(int32_t) * n); e->n_past = P + n; return 0;
}

static void snapshot(lfm_engine *e, int multi) {        // conv state after n_past tokens (cur[l]) -> host copy
  snap *s; if (multi) { s = &e->snaps[e->snap_next_p]; e->snap_next_p = (e->snap_next_p + 1) % 8; } else { s = &e->snaps[8 + e->snap_next_s]; e->snap_next_s = (e->snap_next_s + 1) % (NSNAP - 8); }
  for (int l = 0; l < e->nl; ++l) if (has_conv(l)) { const g6_buf *b = e->cur[l]; if (b != e->csr[l]) civac(b->host, 2 * D * 4); memcpy(s->data + (size_t)l * 2 * D, b->host, 2 * D * 4); }
  s->pos = e->n_past; s->ce = e->body;
}
int lfm_eval(lfm_engine *e, const int32_t *ids, int n) {
  if (n <= 0) return 0; if (e->n_past + n > e->ctx) { fprintf(stderr, "[lfm] context full (%d + %d > %d)\n", e->n_past, n, e->ctx); return -1; }
  const double t0 = g6_now_ms(); int rc = 0; e->logits_ok = 0;
  if (e->PM && n >= e->pf_min) rc = prefill(e, ids, n), e->st.prefill = 1;
  else { e->st.prefill = 0; for (int i = 0; i < n && !rc; ++i) rc = decode_step(e, ids[i], i == n - 1); }
  e->st.eval_ms = g6_now_ms() - t0; e->st.eval_n = n;
  e->head_ok = !rc; if (!rc) snapshot(e, n > 1); return rc;
}
const float *lfm_logits(lfm_engine *e) { if (!e->head_ok) return NULL; if (!e->logits_ok) { g6_invalidate(e->lg); memcpy(e->logits, e->lg->host, NV * 4); e->logits_ok = 1; } return e->logits; }
int lfm_argmax(lfm_engine *e) { if (!e->head_ok) return -1; g6_invalidate(e->nid); return *(const int32_t *)e->nid->host; }

static void restore_state(lfm_engine *e, const float *data) {   // NULL = zero state
  for (int l = 0; l < e->nl; ++l) if (has_conv(l)) { if (data) memcpy(e->csr[l]->host, data + (size_t)l * 2 * D, 2 * D * 4); else memset(e->csr[l]->host, 0, 2 * D * 4); }
  __sync_synchronize(); for (int l = 0; l < e->nl; ++l) if (has_conv(l)) e->cur[l] = e->csr[l];
}
static void zero_kv_from(lfm_engine *e, int pos) {    // stale cells change an EMPTY-cache prefill chunk (all cells masked) by up to 2.4e-4
  if (pos >= e->kv_hi) return;                         // (measured, leak/job2.sh); zero them so a truncated state = a fresh one
  for (int p0 = pos; p0 < e->kv_hi; p0 = (p0 / SEG + 1) * SEG) { const int p1 = (p0 / SEG + 1) * SEG < e->kv_hi ? (p0 / SEG + 1) * SEG : e->kv_hi, nk = p1 - p0;   /* per segment */
    for (int l = 0; l < e->nl; ++l) if (is_attn(l)) for (int h = 0; h < KVH; ++h) { const size_t c0 = (size_t)(p0 / SEG) * KVH * SEG + (size_t)h * SEG + p0 % SEG;
      if (e->k8[l]) memset((int8_t *)e->kc[l]->host + c0 * HD, 0, (size_t)nk * HD); else memset((uint8_t *)e->kc[l]->host + c0 * (HD / 2), 0, (size_t)nk * (HD / 2)); memset((float *)e->ks[l]->host + c0, 0, (size_t)nk * 4); memset((float *)e->vs[l]->host + c0, 0, (size_t)nk * 4);
      if (e->v8[l]) memset((int8_t *)e->vc[l]->host + c0 * HD, 0, (size_t)nk * HD); else memset((uint8_t *)e->vc[l]->host + c0 * (HD / 2), 0, (size_t)nk * (HD / 2)); } }
  __sync_synchronize(); e->kv_hi = pos;
}
static void mask_local(lfm_engine *e, int lc) {   /* decode masks: cells [0, lc) of the current segment open, the rest closed */
  for (int k = 0; k < e->nbk; ++k) { float *mk = e->maskb[k]->host; for (int r = 0; r < 4; ++r) for (int j = 0; j < BKS[k]; ++j) mk[r * BKS[k] + j] = j < lc ? 0.0f : -1000.0f; }
  __sync_synchronize();
}
static void mask_from(lfm_engine *e, int pos) { mask_local(e, pos % SEG); }   /* the token at pos sees cells [seg start, pos) through the masks */
void lfm_reset(lfm_engine *e) { restore_state(e, NULL); mask_from(e, 0); zero_kv_from(e, 0); e->n_past = 0; e->head_ok = 0; e->canon = 0; for (int i = 0; i < NSNAP; ++i) e->snaps[i].pos = -1; for (int i = 0; i < e->nasn; ++i) e->asn[i].pos = -1; e->logits_ok = 0; }
int lfm_truncate(lfm_engine *e, int n_keep) {
  if (n_keep < 0 || n_keep > e->n_past) return -1; if (n_keep == e->n_past) return 0;
  snap *best = NULL; for (int i = 0; i < NSNAP + e->nasn; ++i) { snap *q = i < NSNAP ? &e->snaps[i] : &e->asn[i - NSNAP];
    if (q->pos > n_keep) q->pos = -1; else if (q->pos >= 0 && (!best || q->pos > best->pos)) best = q; }
  const int from = best ? best->pos : 0; restore_state(e, best ? best->data : NULL); if (e->canon > from) e->canon = from;
  mask_from(e, from); zero_kv_from(e, from); e->n_past = from; e->logits_ok = 0; e->head_ok = 0;
  if (n_keep > from) { int32_t *re = malloc(sizeof(int32_t) * (n_keep - from)); memcpy(re, e->hist + from, sizeof(int32_t) * (n_keep - from)); const int rc = lfm_eval(e, re, n_keep - from); free(re); if (rc) return -1; }
  return n_keep - from;
}

int lfm_prompt(lfm_engine *e, const int32_t *ids, int np, int mode, lfm_prompt_info *pi) {
  if (np <= 0) return -1; int lcp = 0; while (lcp < e->n_past && lcp < np && e->hist[lcp] == ids[lcp]) ++lcp; if (lcp > np - 1) lcp = np - 1;
  const int canon = mode == 0 && e->PM; int keep = lcp;
  if (canon) {                                           // resume only where a fresh evaluation of ids would have the same state
    keep = -1;
    if (lcp == np - 1) for (int i = 0; i < NSNAP; ++i) if (e->snaps[i].pos == np - 1 && e->snaps[i].ce) keep = np - 1;   // exact earlier prompt end
    if (keep < 0) { int b = lcp / e->PM * e->PM; if (b > e->canon) b = e->canon; while (b > 0 && (asn_slot(e, b) < 0 || e->asn[asn_slot(e, b)].pos != b)) b -= e->PM; keep = b; }
  }
  int re = 0; if (keep < e->n_past) { re = lfm_truncate(e, keep); if (re < 0) { lfm_reset(e); keep = 0; re = 0; } }
  int rc = 0; const int A = e->PM ? (np - 1) / e->PM * e->PM : 0; e->body = canon;
  if (keep < np - 1) {                                   // body [keep, np-1): full aligned chunks, then the partial one (token steps if short)
    if (canon && A > keep && np - 1 - A > 0 && np - 1 - A < e->pf_min) { rc = lfm_eval(e, ids + keep, A - keep); if (!rc) rc = lfm_eval(e, ids + A, np - 1 - A); }
    else rc = lfm_eval(e, ids + keep, np - 1 - keep);
  }
  e->body = 0; if (!rc) rc = lfm_eval(e, ids + np - 1, 1);   // the last token alone: its conv state snapshot makes an exact resend free
  if (pi) { pi->lcp = lcp; pi->keep = keep; pi->reeval = re; pi->evaluated = np - keep; }
  return rc;
}
