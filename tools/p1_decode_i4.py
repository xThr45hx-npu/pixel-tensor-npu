# Int4 FC tile program + its compiled p1 layout (RE/testing tool; the production packer is C in libnpu_g6).
# Graph: x f32 [1,M,K] (Hadamard-rotated on the CPU) -> FULLY_CONNECTED, int4 weights q [N,K] with a per-output-channel f32
# scale -> h [1,M,N]; with FMA (default): y = h + acc (second input acc f32 [1,M,N]) so a tile loop can accumulate on the NPU.
#   python p1_decode_i4.py build <dir> <N> <K> [M=1] [fma=1]   write probe .tflite files (+ probe.json)
#   python p1_decode_i4.py map <dir>                          after compiling (sp_<name>/p1.bin): derive + save <dir>/i4map.npz
#   python p1_decode_i4.py export <dir> <out.g6i4>            compact tables for the C packer (format below)
# Probes (same idea as p1_decode_i8.py, nibble digits): R, R2 random codes; ONE = R + 1 marks every weight nibble; N0..N2 /
# K0..K2 add a base-16 digit of the row / column index (mod 16), so each weight nibble's (n, k) follows from nibble deltas.
# Row scales are distinct by construction and found as f32 words outside the weight bytes.
# .g6i4: "G6I4MAP1" u32 p1_bytes, u32 N, u32 K, i64 P00, i32 B[N], i32 S[K], i32 scale_word[N], u32 nruns, {u32 off, u32 len,
# bytes} (constant template bytes); nibble position(n, k) = P00 + B[n] + S[k] (nibble index, low nibble first); nibble = q + 8.
import sys, os, json, struct, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from tflb import G, S, OP, BO, T, qparams, pack4

def build(q, s, path, M=1, fma=True):
    N, K = q.shape; g = G(); x = g.t("x", [1, M, K])
    w = g.t("w", [N, K], T.INT4, pack4(q), qparams(s, N)); h = g.t("h", [1, M, N])
    o = S.FullyConnectedOptionsT(); o.keepNumDims = True; g.op(OP.FULLY_CONNECTED, [x, w, -1], [h], BO.FullyConnectedOptions, o)
    if not fma: return g.save([x], [h], path)
    acc = g.t("acc", [1, M, N]); y = g.t("y", [1, M, N]); g.op(OP.ADD, [h, acc], [y], BO.AddOptions, S.AddOptionsT())
    return g.save([x, acc], [y], path)

def probes(N, K):
    rng = np.random.default_rng(99); r = rng.integers(0, 16, (N, K)); r2 = rng.integers(0, 16, (N, K))
    P = {"R": r, "R2": r2, "ONE": r + 1}
    for j in range(3):
        P[f"N{j}"] = r + ((np.arange(N)[:, None] >> (4 * j)) & 15)
        P[f"K{j}"] = r + ((np.arange(K)[None, :] >> (4 * j)) & 15)
    s = (0.001 + 0.01 * (rng.permutation(N) + 1) / (N + 1)).astype(np.float32)
    return {k: ((v % 16) - 8).astype(np.int8) for k, v in P.items()}, s

def nib(b): b = np.frombuffer(b, np.uint8); return np.stack([b & 15, b >> 4], 1).reshape(-1).astype(np.int64)

if __name__ == "__main__":
    mode, d = sys.argv[1], sys.argv[2]
    if mode == "build":
        N, K = int(sys.argv[3]), int(sys.argv[4]); M = int(sys.argv[5]) if len(sys.argv) > 5 else 1; fma = (sys.argv[6] != "0") if len(sys.argv) > 6 else True
        os.makedirs(d, exist_ok=True); P, s = probes(N, K)
        for k, q in P.items(): build(q, s, os.path.join(d, f"i4_{k}.tflite"), M, fma)
        json.dump({"N": N, "K": K, "M": M, "fma": fma}, open(os.path.join(d, "probe.json"), "w")); print("built", list(P))
    elif mode == "map":
        m = json.load(open(os.path.join(d, "probe.json"))); N, K = m["N"], m["K"]; P, s = probes(N, K)
        B = {k: open(os.path.join(d, f"sp_i4_{k}", "p1.bin"), "rb").read() for k in P}
        assert len(set(map(len, B.values()))) == 1, {k: len(v) for k, v in B.items()}
        R = nib(B["R"]); pos = np.nonzero(nib(B["ONE"]) != R)[0]
        dl = {k: (nib(B[k]) - R) % 16 for k in B if k[0] in "NK"}
        n = dl["N0"] + 16 * dl["N1"] + 256 * dl["N2"]; k_ = dl["K0"] + 16 * dl["K1"] + 256 * dl["K2"]
        n, k_ = n[pos], k_[pos]; flat = n * K + k_; cnt = np.bincount(flat, minlength=N * K)
        good = len(pos) == N * K and cnt.max() == 1 and np.all(R[pos] == P["R"].reshape(-1)[flat] + 8)
        print(f"weight nibbles {len(pos)} / {N * K}, max hits {cnt.max()}, offset-binary {bool(good)}")
        PP = np.full(N * K, -1, np.int64); PP[flat] = pos; PP = PP.reshape(N, K)
        Bn = PP[:, 0] - PP[0, 0]; Sk = PP[0, :] - PP[0, 0]; sep = bool(np.array_equal(PP[0, 0] + Bn[:, None] + Sk[None, :], PP))
        print("separable (P00 + B[n] + S[k]):", sep)
        wbytes = np.zeros(len(B["R"]), bool); wbytes[np.unique(pos // 2)] = True
        f32 = np.frombuffer(B["R"][:len(B["R"]) // 4 * 4], np.float32); idx = {v.tobytes(): i for i, v in enumerate(s)}; sw = np.full(N, -1, np.int64)
        for j in range(len(f32)):
            if wbytes[4 * j:4 * j + 4].any(): continue
            h = idx.get(f32[j].tobytes())
            if h is not None: sw[h] = j
        print(f"scale words found {int((sw >= 0).sum())} / {N}")
        const = ~wbytes
        for j in sw[sw >= 0]: const[4 * j:4 * j + 4] = False
        raw = np.frombuffer(B["R"], np.uint8)
        np.savez(os.path.join(d, "i4map.npz"), P00=PP[0, 0], B=Bn, S=Sk, sw=sw, tpl=np.where(const, raw, 0).astype(np.uint8), N=N, K=K, p1=len(raw))
        print("map ok" if good and sep and (sw >= 0).all() else "MAP INCOMPLETE", f"| p1 {len(raw)} B, weight bytes {int(wbytes.sum())}")
    elif mode == "export":
        z = np.load(os.path.join(d, "i4map.npz")); tpl = z["tpl"]; buf = [b"G6I4MAP1", struct.pack("<III", int(z["p1"]), int(z["N"]), int(z["K"])),
              struct.pack("<q", int(z["P00"])), z["B"].astype(np.int32).tobytes(), z["S"].astype(np.int32).tobytes(), z["sw"].astype(np.int32).tobytes()]
        nz = np.nonzero(tpl)[0]; runs = []
        if len(nz):
            st = pv = nz[0]
            for i in nz[1:]:
                if i != pv + 1: runs.append((st, pv + 1)); st = i
                pv = i
            runs.append((st, pv + 1))
        buf.append(struct.pack("<I", len(runs)))
        for a, b in runs: buf += [struct.pack("<II", int(a), int(b - a)), tpl[a:b].tobytes()]
        open(sys.argv[3], "wb").write(b"".join(buf)); print(sys.argv[3], sum(map(len, buf)), "bytes,", len(runs), "template runs")
