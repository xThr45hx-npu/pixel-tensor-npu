#!/usr/bin/env python3
"""hf2emb.py MODEL.safetensors OUT.emb: Qwen3.5's embedding table as int8 with a scale per row, for qwen35.

The exporter's own table (embedder_quantized.tflite) is int4, which is noticeably worse, e.g. in languages other than
English. Only the CPU reads the table, one row per token, so there is nothing to gain from the smaller one.
"""
import json
import struct
import sys

import numpy as np

raw = np.memmap(sys.argv[1], np.uint8, "r")
head = int(raw[:8].view("<u8")[0])
name, t = next((k, v) for k, v in json.loads(raw[8:8 + head].tobytes()).items() if k.endswith("embed_tokens.weight"))
assert t["dtype"] == "BF16", t["dtype"]
rows, dim = t["shape"]
begin, end = t["data_offsets"]
table = raw[8 + head + begin:8 + head + end].view("<u2").reshape(rows, dim)

scale = np.empty(rows, "<f4")
q = np.empty((rows, dim), np.int8)
for i in range(0, rows, 4096):
  x = (table[i:i + 4096].astype(np.uint32) << 16).view(np.float32)
  s = np.maximum(np.abs(x).max(1), 1e-30) / 127
  scale[i:i + 4096] = s
  q[i:i + 4096] = np.rint(x / s[:, None])

with open(sys.argv[2], "wb") as f:
  f.write(b"QWNEMB1\0" + struct.pack("<II", rows, dim))
  scale.tofile(f)
  q.tofile(f)
print(f"{name}: {rows} x {dim}")
