# Decode the compiled p1 layout of the int8 hi/lo FC program (int8 x [1,R,K] → FC int8 per-channel [N,K] → float32 [1,R,N])
# so the runtime can pack GGUF weights itself (RE/testing tool; the production packer is C in libnpu_g6).
#   python p1_decode_i8.py build <dir> <N> <K> [R=2]   write probe .tflite files
#   python p1_decode_i8.py map <dir>                    after compiling (sp_<name>/p1.bin): derive + save the map
# Probe weights q = r + d - 125 with r in [0,125] random, d a base-126 digit of the row (N0..N2) or column (K0..K1):
# no wraparound, so d = q_X - q_R exactly if bytes are linear in q. Bytes equal in R and R2 are not weights.
# Scales: s[n] = 2^-12 * (1 + n / 65536) (distinct, exact in fp32); searched for in p1 as fp32 (also x input scale 1/127).
import sys, os, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from tflb import G, S                                   # tflb.py: builder + TFLite schema (ai-edge-litert)
OP, BO, T = S.BuiltinOperator, S.BuiltinOptions, S.TensorType
def qp(s, n=1): q = S.QuantizationParametersT(); q.scale = np.asarray(s, np.float32).reshape(-1); q.zeroPoint = np.zeros(n, np.int64); q.quantizedDimension = 0; return q
def build(q, s, path, R):
    N, K = q.shape; g = G(); x = g.t("x", [1, R, K], T.INT8, q=qp(1 / 127)); w = g.t("w", [N, K], T.INT8, q.astype(np.int8), qp(s, N))
    y = g.t("y", [1, R, N]); o = S.FullyConnectedOptionsT(); o.keepNumDims = True; g.op(OP.FULLY_CONNECTED, [x, w, -1], [y], BO.FullyConnectedOptions, o); g.save([x], [y], path)
def scales(N): return (2.0 ** -12 * (1 + np.arange(N) / 65536)).astype(np.float32)
if sys.argv[1] == "build":
    d, N, K = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); R = int(sys.argv[5]) if len(sys.argv) > 5 else 2; os.makedirs(d, exist_ok=True)
    rng = np.random.default_rng(7); r, r2 = rng.integers(0, 126, (N, K)), rng.integers(0, 126, (N, K)); n_, k_ = np.meshgrid(np.arange(N), np.arange(K), indexing="ij")
    P = {"R": r, "R2": r2}
    for j in range(3): P[f"N{j}"] = r + (n_ // 126 ** j) % 126
    for j in range(2): P[f"K{j}"] = r + (k_ // 126 ** j) % 126
    for name, v in P.items(): build(v - 125, scales(N), os.path.join(d, name + ".tflite"), R)
    json.dump({"N": N, "K": K, "R": R}, open(os.path.join(d, "probe.json"), "w")); print("built", list(P))
elif sys.argv[1] == "map":
    d = sys.argv[2]; m = json.load(open(os.path.join(d, "probe.json"))); N, K = m["N"], m["K"]
    B = {n: np.fromfile(os.path.join(d, f"sp_{n}", "p1.bin"), np.uint8) for n in ("R", "R2", "N0", "N1", "N2", "K0", "K1")}
    sz = {n: len(b) for n, b in B.items()}; print("p1 sizes", sz, "weights", N * K, "ratio %.4f" % (sz["R"] / (N * K)))
    L = min(sz.values()); A = {n: b[:L].astype(np.int16) for n, b in B.items()}
    w = A["R"] != A["R2"]; print("weight-like bytes", int(w.sum()))
    # signed interpretation of the byte delta
    dl = {n: ((A[n] - A["R"] + 128) % 256) - 128 for n in A}
    nn = dl["N0"] + 126 * dl["N1"] + 126 ** 2 * dl["N2"]; kk = dl["K0"] + 126 * dl["K1"]
    ok = w & (nn >= 0) & (nn < N) & (kk >= 0) & (kk < K)
    pos = np.nonzero(ok)[0]; idx = nn[pos].astype(np.int64) * K + kk[pos]
    print("decoded weight positions", len(pos), "unique", len(np.unique(idx)), "of", N * K)
    # does the stored byte equal q (two's complement) or q+128?
    rq = (np.random.default_rng(7).integers(0, 126, (N, K)) - 125).reshape(-1)
    b = B["R"][pos].astype(np.int16); qv = rq[idx]
    print("byte == q (int8):", float(np.mean(((b + 128) % 256 - 128) == qv)), " byte == q+128:", float(np.mean(b == qv + 128)))
    # scales
    s = scales(N); raw = B["R"].tobytes(); f32 = np.frombuffer(raw[:len(raw) // 4 * 4], np.float32)
    for name, val in (("s_w", s), ("s_w/127", s / 127), ("s_w*127", s * 127)):
        hit = np.isin(f32, val.astype(np.float32)); print(name, "fp32 word hits", int(hit.sum()), "first at word", int(np.argmax(hit)) if hit.any() else -1)
    np.savez(os.path.join(d, "map.npz"), pos=pos, idx=idx, w=w, L=L)
    nonw = np.nonzero(~w)[0]; print("non-weight bytes", len(nonw), "first runs:", nonw[:16], "...")
# ---- generator (reference for the C packer core/src/npu_g6_pack.c g6_pack_i8, C = 64-column chunks): rows go in units of
# 512 (U = ceil(N/512)); row n -> 32-row block b = n/32, unit u = b % U, local row l = (b / U)*32 + n%32. Per unit, per chunk:
# [f32 s_w[n]*s_x for the unit's 512 local rows] then C/4 groups of [512 local rows x 4 bytes (q + 128)].
def gen(q, s, s_x=np.float32(1 / 127), C=64):
    N, K = q.shape; assert K % C == 0; U = (N + 511) // 512; nch = K // C; cb = 512 * (4 + C)
    out = np.zeros(U * nch * cb, np.uint8); sc = (s.astype(np.float32) * np.float32(s_x)).astype(np.float32)
    qq = (q.astype(np.int16) + 128).astype(np.uint8); n = np.arange(N); b = n // 32; u = b % U; l = (b // U) * 32 + n % 32
    for c in range(nch):
        base = u * (nch * cb) + c * cb
        for i in range(N):
            o = base[i]; out[o + 4 * l[i]:o + 4 * l[i] + 4] = sc[i:i + 1].view(np.uint8)
            w = qq[i, c * C:(c + 1) * C].reshape(C // 4, 4); idx = o + 512 * 4 + (np.arange(C // 4) * 512 + l[i]) * 4
            for j in range(4): out[idx + j] = w[:, j]
    return out
if sys.argv[1] == "check":                       # check <tflite> <p1.bin>: regenerate from the tflite's (q, s), compare
    m = S.ModelT.InitFromObj(S.Model.GetRootAs(open(sys.argv[2], "rb").read(), 0)); sg = m.subgraphs[0]
    w = [t for t in sg.tensors if t.name == b"w"][0]; N, K = w.shape
    q = np.frombuffer(bytes(m.buffers[w.buffer].data), np.int8).reshape(N, K); s = np.asarray(w.quantization.scale, np.float32)
    p = np.fromfile(sys.argv[3], np.uint8); g = gen(q, s); print(sys.argv[2], "N", N, "K", K, "p1", len(p), "gen", len(g), "identical:", np.array_equal(g, p), "diff bytes", int((g[:len(p)] != p[:len(g)]).sum()))
