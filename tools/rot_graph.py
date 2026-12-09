# Graph of the rotated per-channel int4 expert program (M tokens): x' (rotated on the CPU) -> FC w13 [3584,2048]
# -> SPLIT gate/up -> silu(gate) * up -> RESHAPE [1,7M,256] -> FC with the fixed +-1 H256 (int4, scale 1/16)
# -> RESHAPE [1,M,1792] -> FC w2 [2048,1792] -> y.  Weights: int4 q in [-8,7] with per-row fp32 scales.
# Used for both the production program and the p1 layout probes, so their layouts match.
import sys, os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from tflb import G, S                                   # tflb.py: builder + TFLite schema (ai-edge-litert)
OP, BO = S.BuiltinOperator, S.BuiltinOptions
def hadamard(n):
    H = np.ones((1, 1))
    while H.shape[0] < n: H = np.block([[H, H], [H, -H]])
    return H
H256 = hadamard(256)
def build(q13, s13, q2, s2, path, M=1):
    g = G(); x = g.t("x", [1, M, 2048])
    h = g.fc_pc(x, M, q13, np.asarray(s13, np.float32), "w13")
    gt, ut = g.t("gate", [1, M, 1792]), g.t("up", [1, M, 1792]); ax = g.t("ax", [], S.TensorType.INT32, np.array([2], np.int32))
    so = S.SplitOptionsT(); so.numSplits = 2; g.op(OP.SPLIT, [ax, h], [gt, ut], BO.SplitOptions, so)
    sg_ = g.t("sig", [1, M, 1792]); g.op(OP.LOGISTIC, [gt], [sg_]); sl = g.t("silu", [1, M, 1792]); g.op(OP.MUL, [gt, sg_], [sl], BO.MulOptions, S.MulOptionsT())
    a = g.t("act", [1, M, 1792]); g.op(OP.MUL, [sl, ut], [a], BO.MulOptions, S.MulOptionsT())
    s1 = g.t("shape1", [3], S.TensorType.INT32, np.array([1, 7 * M, 256], np.int32)); s2_ = g.t("shape2", [3], S.TensorType.INT32, np.array([1, M, 1792], np.int32))
    a7 = g.t("act7", [1, 7 * M, 256]); g.op(OP.RESHAPE, [a, s1], [a7])
    r7 = g.fc_pc(a7, 7 * M, H256.astype(np.int8), np.full(256, 1 / 16, np.float32), "h256")
    ar = g.t("act_rot", [1, M, 1792]); g.op(OP.RESHAPE, [r7, s2_], [ar])
    y = g.fc_pc(ar, M, q2, np.asarray(s2, np.float32), "w2"); return g.save([x], [y], path)
def build_x4(q13s, s13s, q2s, s2s, path, M=16):
    """4 rotated experts sharing one input x [1,M,2048] → 4 outputs [1,M,2048] (one call per MoE layer at decode)."""
    g = G(); x = g.t("x", [1, M, 2048]); ys = []
    for e in range(4):
        h = g.fc_pc(x, M, q13s[e], np.asarray(s13s[e], np.float32), f"w13_{e}")
        gt, ut = g.t(f"gate{e}", [1, M, 1792]), g.t(f"up{e}", [1, M, 1792]); ax = g.t(f"ax{e}", [], S.TensorType.INT32, np.array([2], np.int32))
        so = S.SplitOptionsT(); so.numSplits = 2; g.op(OP.SPLIT, [ax, h], [gt, ut], BO.SplitOptions, so)
        sg_ = g.t(f"sig{e}", [1, M, 1792]); g.op(OP.LOGISTIC, [gt], [sg_]); sl = g.t(f"silu{e}", [1, M, 1792]); g.op(OP.MUL, [gt, sg_], [sl], BO.MulOptions, S.MulOptionsT())
        a = g.t(f"act{e}", [1, M, 1792]); g.op(OP.MUL, [sl, ut], [a], BO.MulOptions, S.MulOptionsT())
        s1 = g.t(f"shape1_{e}", [3], S.TensorType.INT32, np.array([1, 7 * M, 256], np.int32)); s2_ = g.t(f"shape2_{e}", [3], S.TensorType.INT32, np.array([1, M, 1792], np.int32))
        a7 = g.t(f"act7_{e}", [1, 7 * M, 256]); g.op(OP.RESHAPE, [a, s1], [a7])
        r7 = g.fc_pc(a7, 7 * M, H256.astype(np.int8), np.full(256, 1 / 16, np.float32), f"h256_{e}")
        ar = g.t(f"act_rot{e}", [1, M, 1792]); g.op(OP.RESHAPE, [r7, s2_], [ar])
        ys.append(g.fc_pc(ar, M, q2s[e], np.asarray(s2s[e], np.float32), f"w2_{e}"))
    return g.save([x], ys, path)
