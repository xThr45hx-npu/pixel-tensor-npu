// img_head.h — what a PNG / JPEG says about itself, read BEFORE anything is decoded: type, size, layout, and whether the file is whole. Used by the server (C) and by the encoder process (C++).
#pragma once
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#define IMG_MAX_FILE (20u << 20)                                 /* bytes of one picture file */
#define IMG_MAX_SIDE 16384
#define IMG_MAX_PNG 25000000L                                    /* pixels; a PNG needs up to ~16 bytes per pixel while it is decoded */
#define IMG_MAX_JPG 52000000L                                    /* a 50 MP phone photo */
#define IMG_MAX_RATIO 20
typedef struct { int type, w, h, ch, bits; } ImgHead;            // type 1 = PNG, 2 = JPEG
static inline uint32_t img_be32(const uint8_t *p) { return (uint32_t)p[0] << 24 | (uint32_t)p[1] << 16 | (uint32_t)p[2] << 8 | p[3]; }
static inline const char *img_png(const uint8_t *p, size_t n, ImgHead *h) {
  static const uint8_t CH[7] = { 1, 0, 3, 3, 2, 0, 4 }; if (n < 33 || img_be32(p + 8) != 13 || memcmp(p + 12, "IHDR", 4)) return "the PNG file is damaged or cut off";
  const uint32_t w = img_be32(p + 16), ht = img_be32(p + 20); if (!w || !ht || w > 0x7fffffffu || ht > 0x7fffffffu || p[25] > 6 || !CH[p[25]] || p[24] > 16) return "the PNG header is damaged";
  h->type = 1; h->w = w > 1000000000u ? 1000000000 : (int)w; h->h = ht > 1000000000u ? 1000000000 : (int)ht; h->ch = CH[p[25]]; h->bits = p[24]; int dat = 0;
  for (size_t o = 8;;) {                                         // every chunk up to IEND must be there
    if (n - o < 12) return "the PNG file is cut off"; const size_t l = img_be32(p + o); if (l > n - o - 12) return "the PNG file is cut off";
    if (!memcmp(p + o + 4, "IDAT", 4)) dat = 1; if (!memcmp(p + o + 4, "IEND", 4)) return dat ? NULL : "the PNG file holds no picture"; o += 12 + l; }
}
static inline const char *img_jpg(const uint8_t *p, size_t n, ImgHead *h) {
  h->type = 2; h->w = 0;
  for (size_t o = 2;;) {
    while (o < n && p[o] == 0xFF && o + 1 < n && p[o + 1] == 0xFF) ++o;
    if (n - o < 4 || o >= n) return "the JPEG file is cut off"; if (p[o] != 0xFF) return "the JPEG file is damaged";
    const int m = p[o + 1]; if (m == 0xD8 || m == 0x01 || (m >= 0xD0 && m <= 0xD7)) { o += 2; continue; } if (m == 0xD9) return "the JPEG file holds no picture";
    const size_t l = (size_t)p[o + 2] << 8 | p[o + 3]; if (l < 2) return "the JPEG file is damaged"; if (l > n - o - 2) return "the JPEG file is cut off";
    if (m >= 0xC0 && m <= 0xCF && m != 0xC4 && m != 0xC8 && m != 0xCC) {
      if (m > 0xC2) return "this kind of JPEG (lossless or arithmetic) is not supported"; if (l < 8) return "the JPEG file is damaged";
      h->bits = p[o + 4]; h->h = p[o + 5] << 8 | p[o + 6]; h->w = p[o + 7] << 8 | p[o + 8]; h->ch = p[o + 9]; if (!h->w || !h->h) return "the JPEG header is damaged"; }
    o += 2 + l;
    if (m == 0xDA) { if (!h->w) return "the JPEG file is damaged"; for (; o + 1 < n; ++o) if (p[o] == 0xFF && p[o + 1] == 0xD9) return NULL; return "the JPEG file is cut off"; } }   // the end marker (a motion photo has more behind it)
}
static inline const char *img_head(const uint8_t *p, size_t n, ImgHead *h) {   // NULL = whole file, size within the limits
  memset(h, 0, sizeof *h); if (n > IMG_MAX_FILE) return "the picture file is larger than 20 MB"; const char *e;
  if (n >= 8 && !memcmp(p, "\x89PNG\r\n\x1a\n", 8)) e = img_png(p, n, h); else if (n >= 3 && p[0] == 0xFF && p[1] == 0xD8 && p[2] == 0xFF) e = img_jpg(p, n, h); else return "only PNG and JPEG pictures are supported";
  if (h->w && h->h) { const long long a = (long long)h->w * h->h;  // the size first: the clearer message for a huge picture that is also cut off
    if (h->w > IMG_MAX_SIDE || h->h > IMG_MAX_SIDE) return "the picture is wider or higher than 16384 pixels"; if (a > (h->type == 1 ? IMG_MAX_PNG : IMG_MAX_JPG)) return h->type == 1 ? "the PNG has more than 25 million pixels" : "the JPEG has more than 52 million pixels";
    if ((long long)h->w > (long long)h->h * IMG_MAX_RATIO || (long long)h->h > (long long)h->w * IMG_MAX_RATIO) return "the picture is too narrow (more than 20 to 1)"; }
  return e;
}
