# tflb.py — minimal TFLite flatbuffer graph builder for the template / probe tools (one subgraph, static shapes).
# Schema: TFLite's generated Python classes from the LiteRT package (`pip install ai-edge-litert flatbuffers`, the same
# environment that runs Google's Tensor compiler); a local tools_schema.py (flatc output of schema.fbs) is used if present.
import numpy as np, flatbuffers
try:
    import tools_schema as S                                   # optional local copy
except ImportError:
    from ai_edge_litert import schema_py_generated as S
OP, BO, T = S.BuiltinOperator, S.BuiltinOptions, S.TensorType

def pack4(v):
    """int4 values -> bytes, two per byte, low nibble first (TFLite INT4 layout)."""
    u = (np.asarray(v).reshape(-1).astype(np.int16) & 0xF).astype(np.uint8); return (u[0::2] | (u[1::2] << 4)).astype(np.uint8)

def qparams(scale, n=None, dim=0):
    q = S.QuantizationParametersT(); q.scale = np.asarray(scale, np.float32).reshape(-1)
    q.zeroPoint = np.zeros(n or q.scale.size, np.int64); q.quantizedDimension = dim; return q

class G:
    """g = G(); x = g.t("x", [1, R, K], T.INT8, q=qparams(1/127)); ...; g.op(OP.X, ins, outs, BO.XOptions, opts); g.save(ins, outs, path)"""
    def __init__(s):
        s.m = S.ModelT(); s.m.version = 3; s.m.buffers = [S.BufferT()]; s.m.operatorCodes = []
        s.sg = S.SubGraphT(); s.sg.tensors = []; s.sg.operators = []; s.codes = {}
    def buf(s, d):
        b = S.BufferT(); b.data = np.frombuffer(np.ascontiguousarray(d).tobytes(), np.uint8); s.m.buffers.append(b); return len(s.m.buffers) - 1
    def t(s, name, shape, tt=T.FLOAT32, data=None, q=None):
        x = S.TensorT(); x.name = name.encode(); x.shape = np.array(shape, np.int32); x.type = tt
        x.buffer = s.buf(data) if data is not None else 0; x.quantization = q; s.sg.tensors.append(x); return len(s.sg.tensors) - 1
    def op(s, code, ins, outs, opt_type=0, opts=None):
        if code not in s.codes:
            oc = S.OperatorCodeT(); oc.builtinCode = code; oc.deprecatedBuiltinCode = min(code, 127); oc.version = 1
            s.m.operatorCodes.append(oc); s.codes[code] = len(s.m.operatorCodes) - 1
        o = S.OperatorT(); o.opcodeIndex = s.codes[code]; o.inputs = np.array(ins, np.int32); o.outputs = np.array(outs, np.int32)
        o.builtinOptionsType = opt_type; o.builtinOptions = opts; s.sg.operators.append(o)
    def fc_pc(s, x, M, q, sc, name):
        """x [1,M,K] -> y [1,M,N]: one FULLY_CONNECTED, int4 weights q [N,K] with a per-output-channel scale sc [N]."""
        N, K = q.shape; w = s.t(name + "_w", [N, K], T.INT4, pack4(q), qparams(sc, N)); y = s.t(name + "_y", [1, M, N])
        o = S.FullyConnectedOptionsT(); o.keepNumDims = True; s.op(OP.FULLY_CONNECTED, [x, w, -1], [y], BO.FullyConnectedOptions, o); return y
    def save(s, ins, outs, path):
        s.sg.inputs = np.array(ins, np.int32); s.sg.outputs = np.array(outs, np.int32); s.sg.name = b"main"; s.m.subgraphs = [s.sg]
        b = flatbuffers.Builder(0); b.Finish(s.m.Pack(b), file_identifier=b"TFL3"); open(path, "wb").write(b.Output()); return len(b.Output())
