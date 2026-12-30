// SPDX-License-Identifier: Apache-2.0
// patch_desc.hpp — Template-independent FlatBuffer patcher for Tensor G6 desc.bin (DGC0 -> DWS0 -> Executable).
// Locates narrow_mem, dive_model_info (p2.bin size), in/out port byte sizes, and [1, M, 2048] tensor dims
// directly from the FlatBuffer tables so any SDK 2.1/2.3 single-expert template works (e.g. kernels/exprot_m16).
#pragma once
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace ft_desc {

using Bytes = std::vector<uint8_t>;

static inline uint32_t rd32(const Bytes &b, size_t p) {
  if (p + 4 > b.size()) throw std::runtime_error("desc.bin OOB rd32");
  uint32_t v;
  std::memcpy(&v, b.data() + p, 4);
  return v;
}
static inline int32_t rdi32(const Bytes &b, size_t p) {
  return int32_t(rd32(b, p));
}
static inline uint16_t rd16(const Bytes &b, size_t p) {
  if (p + 2 > b.size()) throw std::runtime_error("desc.bin OOB rd16");
  uint16_t v;
  std::memcpy(&v, b.data() + p, 2);
  return v;
}
static inline void wr32(Bytes &b, size_t p, uint32_t v) {
  if (p + 4 > b.size()) throw std::runtime_error("desc.bin OOB wr32");
  std::memcpy(b.data() + p, &v, 4);
}
static inline void wr64(Bytes &b, size_t p, uint64_t v) {
  if (p + 8 > b.size()) throw std::runtime_error("desc.bin OOB wr64");
  std::memcpy(b.data() + p, &v, 8);
}
static inline size_t fb_ref(const Bytes &b, size_t p) {
  return p + rd32(b, p);
}
static inline size_t fb_field(const Bytes &b, size_t t, uint32_t idx) {
  size_t vt = size_t(int64_t(t) - int64_t(rdi32(b, t)));
  if (4 + 2 * idx + 2 > rd16(b, vt)) return 0;
  uint16_t off = rd16(b, vt + 4 + 2 * idx);
  return off ? t + off : 0;
}
static inline std::string fb_str(const Bytes &b, size_t p) {
  if (!p) return "";
  size_t s = fb_ref(b, p);
  uint32_t len = rd32(b, s);
  if (s + 4 + len > b.size()) throw std::runtime_error("desc.bin OOB str");
  return std::string(reinterpret_cast<const char *>(b.data() + s + 4), len);
}

// Patch desc.bin for M rows (16 or 32), narrow_bytes (16 * NA_TOP + 512), and p2_bytes.
static inline void patch_desc(Bytes &desc, uint32_t narrow_bytes, uint32_t p2_bytes, uint32_t M) {
  const size_t r = fb_ref(desc, 0);
  const size_t wv = fb_ref(desc, fb_field(desc, r, 0));
  const size_t wbase = wv + 4;
  const size_t wr = wbase + rd32(desc, wbase);

  const size_t sgv = fb_ref(desc, fb_field(desc, wr, 3));
  const size_t sg = fb_ref(desc, sgv + 4);

  // 1. Subgraph.tensors: update dive_model_info (p2 size) and [1, *, 2048] input/output dims if M != 16
  const size_t tv = fb_ref(desc, fb_field(desc, sg, 0));
  const uint32_t nt = rd32(desc, tv);
  bool found_p2 = false;
  int patched_io_dims = 0;
  for (uint32_t i = 0; i < nt; ++i) {
    const size_t t = fb_ref(desc, tv + 4 + 4 * i);
    const std::string nm = fb_str(desc, fb_field(desc, t, 2));
    const size_t dv = fb_ref(desc, fb_field(desc, t, 0));
    const uint32_t nd = rd32(desc, dv);
    if (nm == "dive_model_info" && nd == 1) {
      wr32(desc, dv + 4, p2_bytes);
      found_p2 = true;
    } else if (nd == 3 && rd32(desc, dv + 4) == 1u && rd32(desc, dv + 12) == 2048u) {
      if (rd32(desc, dv + 8) != M) wr32(desc, dv + 8, M);
      ++patched_io_dims;
    }
  }
  if (!found_p2) throw std::runtime_error("patch_desc: dive_model_info tensor not found");
  if (patched_io_dims < 2) throw std::runtime_error("patch_desc: expected 2 [1,M,2048] IO tensors");

  // 2. Executable table: update narrow_mem (field 14) and in[0]/out[0] byte sizes (fields 3, 4)
  const size_t opv = fb_ref(desc, fb_field(desc, sg, 3));
  const size_t op0 = fb_ref(desc, opv + 4);
  const size_t det = fb_ref(desc, fb_field(desc, op0, 1));
  const size_t mv  = fb_ref(desc, fb_field(desc, det, 0));
  const size_t ebase = mv + 4;
  const size_t er = ebase + rd32(desc, ebase);
  const size_t ev = fb_ref(desc, fb_field(desc, er, 1));
  const size_t ex = fb_ref(desc, ev + 4);

  const size_t nar_off = fb_field(desc, ex, 14);
  if (!nar_off) throw std::runtime_error("patch_desc: Executable narrow_mem field 14 missing");
  wr32(desc, nar_off, narrow_bytes);

  const uint32_t io_bytes = M * 8192u;
  for (uint32_t fld : {3u, 4u}) {
    const size_t pv = fb_ref(desc, fb_field(desc, ex, fld));
    if (rd32(desc, pv) < 1) throw std::runtime_error("patch_desc: missing IO port");
    const size_t pt = fb_ref(desc, pv + 4);
    const size_t f1 = fb_field(desc, pt, 1);
    const size_t f3 = fb_field(desc, pt, 3);
    if (f1 && rd32(desc, f1) != io_bytes) wr32(desc, f1, io_bytes);
    if (f3) {
      uint64_t cur = 0;
      std::memcpy(&cur, desc.data() + f3, 8);
      if (cur != io_bytes) wr64(desc, f3, io_bytes);
    }
  }
}

}  // namespace ft_desc
