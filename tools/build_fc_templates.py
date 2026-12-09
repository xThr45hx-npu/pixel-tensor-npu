# Template NPU programs for the llama.cpp backend: int8 hi/lo FC (x int8 [1,R,K], nominal scale 1/127) with int8
# per-channel weights [N,K] -> float32 [1,R,N]. The weights only have to be valid: the runtime replaces p1 with weights
# packed from the GGUF (core/src/npu_g6_pack.c); `p1_decode_i8.py check` compares that packer with the compiler's p1.
#   python build_fc_templates.py <outdir> [R,R,...] [NxK,NxK,...]     (defaults: R = 2; the LFM2.5-8B-A1B shapes)
# Then compile each .tflite for Tensor_G6 (one partition), split it (tools/aot/split_dgc0.py) and add a manifest line.
import sys, os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import p1_decode_i8 as P
SHAPES = ["6144x2048", "2048x2048", "512x2048", "7168x2048", "2048x7168", "32000x2048"]
def q8pc(M): s = np.abs(M).max(1) / 127; s = np.where(s == 0, 1, s).astype(np.float32); return np.clip(np.round(M / s[:, None]), -127, 127).astype(np.int8), s
out = sys.argv[1]; Rs = [int(r) for r in sys.argv[2].split(",")] if len(sys.argv) > 2 else [2]
shapes = sys.argv[3].split(",") if len(sys.argv) > 3 else SHAPES; os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(1)
for shp in shapes:
    N, K = (int(v) for v in shp.split("x")); q, s = q8pc(rng.standard_normal((N, K)).astype(np.float32) * 0.02)
    for R in Rs: P.build(q, s, os.path.join(out, f"fc{shp}_r{R}.tflite"), R); print("built", shp, R, flush=True)
