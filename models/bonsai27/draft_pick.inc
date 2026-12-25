// Which pass to run next (BN_AD=0: always the T=4 verify, prompt lookup before DSpark; 2: as 0, but prompt lookup only for a long repeat; default; 1: also picks the pass). The NPU's Markov step returns only the best token, so the
// confidence comes from the shared head's logits: p = softmax(scale * logit + Markov bias) of the drafted token. The bias is only computed for tokens near the top;
// the rest counts with the mean factor of those (a flat distribution has most of its mass there). It is well calibrated.
// The CPU works on row k while the NPU does Markov step k+1.
static int g_ad = -1, g_ad_two, g_ad_min = 12; static float g_ds_rsc[MAXB], g_ad_p[MAXB];
static inline float32x4_t exp_fast(float32x4_t x) {              // ~0.2 %: 2^i * quadratic, x <= 0
  const float32x4_t t = vmaxq_f32(vmulq_n_f32(x, 1.44269504f), vdupq_n_f32(-100)), i = vrndmq_f32(t), f = vsubq_f32(t, i);
  return vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(vfmaq_f32(vdupq_n_f32(1.0f), f, vfmaq_n_f32(vdupq_n_f32(0.6565f), f, 0.3435f))), vshlq_n_s32(vcvtq_s32_f32(i), 23)));
}
static float conf_row(int k, int prev, int dk) {
  enum { NC = 2048 }; static int id[NC + 1]; static float x[NC + 1], y[NC + 1]; float a[256], m = -INFINITY; const int mask = dspark_mask_token(g_ds); const float s = g_ds_rsc[k];
  for (int j = 0; j < NHEAD_PROG; ++j) {
    const float *l = g_lg4[j].host + (size_t)k * g_head_n[j]; const int N = g_head_n[j]; float32x4_t v[4]; for (int z = 0; z < 4; ++z) v[z] = vdupq_n_f32(-1e30f);
    int i = 0; for (; i + 16 <= N; i += 16) for (int z = 0; z < 4; ++z) v[z] = vmaxq_f32(v[z], vld1q_f32(l + i + 4 * z));
    float b = vmaxvq_f32(vmaxq_f32(vmaxq_f32(v[0], v[1]), vmaxq_f32(v[2], v[3]))); for (; i < N; ++i) b = l[i] > b ? l[i] : b; m = b > m ? b : m;
  }
  double all = 0;                                                // sum of exp(s * (logit - max)) over the whole vocabulary
  for (int j = 0; j < NHEAD_PROG; ++j) {
    const float *l = g_lg4[j].host + (size_t)k * g_head_n[j]; const int N = g_head_n[j]; const float32x4_t mm = vdupq_n_f32(m); float32x4_t e0 = vdupq_n_f32(0), e1 = e0; int i = 0;
    for (; i + 8 <= N; i += 8) { e0 = vaddq_f32(e0, exp_fast(vmulq_n_f32(vsubq_f32(vld1q_f32(l + i), mm), s))); e1 = vaddq_f32(e1, exp_fast(vmulq_n_f32(vsubq_f32(vld1q_f32(l + i + 4), mm), s))); }
    all += vaddvq_f32(vaddq_f32(e0, e1)); for (; i < N; ++i) all += expf(s * (l[i] - m));
  }
  int n = 0; dspark_markov_a(g_ds, prev, a);
  for (float w = 9; w > 1; w -= 2) {                             // a flat distribution has thousands of tokens near the top: narrow the window
    const float cut = m - w / s; const float32x4_t c = vdupq_n_f32(cut); n = 0;
    for (int j = 0, off = 0; j < NHEAD_PROG && n < NC; off += g_head_n[j++]) {
      const float *l = g_lg4[j].host + (size_t)k * g_head_n[j]; const int N = g_head_n[j]; if (dk >= off && dk < off + N) { id[n] = id[0]; x[n] = x[0]; id[0] = dk; x[0] = s * (l[dk - off] - m); n++; }
      for (int i = 0; i < N && n < NC; i += 8) { if (i + 8 <= N && !vmaxvq_u32(vcgtq_f32(vmaxq_f32(vld1q_f32(l + i), vld1q_f32(l + i + 4)), c))) continue;
        for (int z = i; z < i + 8 && z < N && n < NC; ++z) if (l[z] > cut && off + z != dk && off + z != mask) { id[n] = off + z; x[n++] = s * (l[z] - m); } }
    }
    if (n < NC) break;
  }
  int at = -1; for (int i = 0; i < n; ++i) if (id[i] == dk) at = i;
  if (at < 0) return 0;
  dspark_markov_biases(g_ds, id, n, a, y); double z = 0, near = 0, fac = 0; for (int i = 0; i < n; ++i) { const double e = expf(x[i]), b = expf(y[i]); z += e * b; near += e; fac += b; }
  if (all > near) z += (all - near) * fac / n;
  return (float)(expf(x[at] + y[at]) / z);
}
// Take the pass with the most expected tokens after paying for its time at AD_RATE tokens per ms. Round costs in ms at 1190 MHz, each with one draft; only their
// ratios matter, so a slower clock changes nothing, and the T=4 / T=1 threshold stays near 0.35 expected drafts at 60k context too (both passes get longer).
enum { AD_ONE, AD_TWO, AD_FOUR, AD_N }; static const float AD_RATE = 0.0058f, AD_MS[AD_N] = { 217, 224, 277 };
static const float AD_REDO[2][AD_N] = { { 0, 20, 27 }, { 0, 12, 14 } };   // extra time of a partly wrong round: rerun | commit program (estimate)
#define ADR(k) AD_REDO[g_commit != NULL][k]
static long g_ad_cnt[AD_N + 1], g_ad_acc[AD_N + 1];
static void ad_note(int kind, int ntok) { g_ad_cnt[kind]++; g_ad_acc[kind] += ntok - 1; }
static int ad_pick(int nd) {                                     // drafts to verify: nd (T=4), 1 (T=2 programs, g_ad_two), 0 (one-token pass)
  if (nd < 3 || g_ad == 2) return nd;
  const float p1 = g_ad_p[0], p2 = p1 * g_ad_p[1], p3 = p2 * g_ad_p[2], v1 = 1 - AD_RATE * AD_MS[AD_ONE];
  const float v4 = 1 + p1 + p2 + p3 - AD_RATE * (AD_MS[AD_FOUR] + (1 - p3) * ADR(AD_FOUR)), v2 = g_ad_two ? 1 + p1 - AD_RATE * (AD_MS[AD_TWO] + (1 - p1) * ADR(AD_TWO)) : -1e9f;
  return v4 >= v1 && v4 >= v2 ? nd : v2 >= v1 ? 1 : 0;
}
static int lookup_long(const int *h, int n, int *out, int maxd, int len) {   // only a long repeated run: the tokens after the most recent earlier copy of the last len tokens
  if (n < len + 1) return 0;
  const int *suf = h + n - len; for (int k = 0; k < len; ++k) if (suf[k] < 0) return 0;   // a picture row (-1) among them
  for (int i = n - len - 1; i >= 0; --i) if (h[i + len - 1] == suf[len - 1] && !memcmp(h + i, suf, len * sizeof(int))) { if (i + len + maxd > n) continue; for (int k = 0; k < maxd; ++k) if (h[i + len + k] < 0) return 0; memcpy(out, h + i + len, maxd * sizeof(int)); return maxd; }
  return 0;
}
static int ds_draft(int anchor, int pos, int *d, int nd);
static int ad_draft(int t, int pos, const int *h, int nh, int *d, int maxd, int *src) {   // src: 1 = lookup, 2 = DSpark
  *src = 0; if (maxd <= 0) return 0;
  if (lookup_long(h, nh, d, maxd, g_ad_min)) { *src = 1; return maxd; }
  if (maxd < 3) return 0;                                        // the last two tokens of a length limit: one-token passes are cheaper than a partial chunk
  *src = 2; ds_draft(t, pos, d, 3); return ad_pick(3);
}
static void ad_init(void) {
  const char *e = getenv("BN_AD"); g_ad = g_ds && g_ds_npu && g_mk_prog ? (e ? atoi(e) : 2) : 0; if (getenv("BN_AD_LOOKUP")) g_ad_min = atoi(getenv("BN_AD_LOOKUP"));
}
static void ad_print(void) {
  if (g_ad > 0) fprintf(stderr, "[bonsai_npu] rounds: %ld one-token, %ld two-token (+%ld drafts), %ld four-token (+%ld), %ld from a long repeat (+%ld)\n",
    g_ad_cnt[0], g_ad_cnt[1], g_ad_acc[1], g_ad_cnt[2], g_ad_acc[2], g_ad_cnt[3], g_ad_acc[3]);
}
