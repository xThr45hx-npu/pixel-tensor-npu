// pics.inc — picture rows in the conversation. A picture is n = nx * ny rows of ready-made embeddings (bnv_enc); its rows are -1 in the token list. Every row has its own place in the caches as before,
// but the rotary position of a picture row is a triple (Qwen3-VL): time = P for the whole picture, height = P + line, width = P + column, and the text after it goes on at P + max(nx, ny).
// So row number and position differ after the first picture. Text rows: time = height = width, exactly the old numbers.
enum { MAXPIC = 16 };
typedef struct { size_t off; uint64_t h[2]; int32_t row, n, nx, ny, npos; } Pic;   // off: where <|image_pad|> stands in the conversation text; h: hash of the file + row limit; row: its first row
static Pic g_pic[MAXPIC]; static int g_npic; static const float *g_pemb[MAXPIC];   // pictures of the loaded conversation, in order; g_pemb: rows of those that are being read now
static void pics_cut(int pos) { while (g_npic && g_pic[g_npic - 1].row >= pos) g_pemb[--g_npic] = NULL; }   // the state went back to row pos
static int row_pos(int row, int p[3]) {                          // p = time, height, width; 1 = a picture row
  int gap = 0;
  for (int k = 0; k < g_npic; ++k) { const Pic *q = &g_pic[k]; if (row < q->row) break;
    if (row < q->row + q->n) { const int i = row - q->row, P = q->row - gap; p[0] = P; p[1] = P + i / q->nx; p[2] = P + i % q->nx; return 1; }
    gap += q->n - q->npos; }
  p[0] = p[1] = p[2] = row - gap; return 0;
}
// rotary angles of one row, plain version. Interleaved sections 11 / 11 / 10 of the 32 frequencies: t h w t h w ... (qwen35.rope.dimension_sections; ggml_mrope_cache_init, is_imrope)
static void rope_row(int row, float *cs, float *sn) {
  int p[3]; row_pos(row, p); for (int i = 0; i < NROT / 2; ++i) { const int pos = p[i % 3]; const float th = pos * powf(ROPE_BASE, -2.0f * i / NROT); cs[i] = cosf(th); sn[i] = sinf(th); }
}
static int pics_ready(int from, int to) {                        // every picture row in [from, to) has its numbers
  for (int k = 0; k < g_npic; ++k) if (g_pic[k].row < to && g_pic[k].row + g_pic[k].n > from && !g_pemb[k]) return 0;
  return 1;
}
static void embed_in(int tok, int row, float *x) {               // input row of the first layer
  if (tok >= 0) { embed_row(tok, x); return; }
  for (int k = 0; k < g_npic; ++k) if (row >= g_pic[k].row && row < g_pic[k].row + g_pic[k].n && g_pemb[k]) { memcpy(x, g_pemb[k] + (size_t)(row - g_pic[k].row) * D, D * 4); return; }
  fprintf(stderr, "[bonsai_npu] row %d has no token and no picture\n", row); exit(5);   // cannot happen: pics_ready() is asked before reading
}
