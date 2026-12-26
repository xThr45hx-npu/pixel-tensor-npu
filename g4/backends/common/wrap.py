#!/usr/bin/env python3
"""Make a model file for ONNX Runtime, MNN or ExecuTorch around a finished Tensor G3/G4 NPU program.

  wrap.py program.tflite --onnx model.onnx --mnn model.mnn --pte model.pte      (any of the three)

The .onnx and the .mnn are tiny and point to the program by file name: keep both files in one folder. The .pte holds the program.
For a bare .dgc0 say what goes in and out:  --in x:f32:1,2048 --out y:f32:1,2048
Needs the Python package flatbuffers (for .mnn and .pte).
"""
import argparse, math, os, struct

TYPES = ["f32", "f16", "i8", "u8", "i32", "i16"]
SIZE = dict(f32=4, f16=2, i8=1, u8=1, i32=4, i16=2)


def tflite_io(b):
    """(name, type, shape) of the inputs and outputs of a compiled .tflite"""
    u32 = lambda o: struct.unpack_from("<I", b, o)[0]
    i32 = lambda o: struct.unpack_from("<i", b, o)[0]
    u16 = lambda o: struct.unpack_from("<H", b, o)[0]
    def field(t, n):
        v = t - i32(t)
        return t + u16(v + 4 + 2 * n) if 4 + 2 * n < u16(v) and u16(v + 4 + 2 * n) else 0
    ref = lambda o: o + u32(o)
    graphs = ref(field(u32(0), 2))
    g = ref(graphs + 4)
    if u32(graphs) != 1 or u32(ref(field(g, 3))) != 1:
        raise SystemExit("not a finished NPU program: the .tflite has to hold exactly one compiled step")
    tensors, kinds = ref(field(g, 0)), {0: "f32", 1: "f16", 2: "i32", 3: "u8", 7: "i16", 9: "i8"}
    def ports(n):
        v, out = ref(field(g, n)), []
        for k in range(u32(v)):
            t = ref(tensors + 4 + 4 * u32(v + 4 + 4 * k))
            s, ty, nm = ref(field(t, 0)), field(t, 1), ref(field(t, 3))
            out.append((b[nm + 4:nm + 4 + u32(nm)].decode(), kinds[b[ty] if ty else 0], [i32(s + 4 + 4 * i) for i in range(u32(s))]))
        return out
    return ports(1), ports(2)


# ---------------------------------------------------------------- ONNX: one EPContext node, ONNX Runtime's own kind for finished programs
def onnx(path, rel, ins, outs):
    def vi(n):
        r = b""
        while n > 127:
            r, n = r + bytes([n & 127 | 128]), n >> 7
        return r + bytes([n])
    num = lambda f, v: vi(f << 3) + vi(v)
    msg = lambda f, v: vi(f << 3 | 2) + vi(len(v)) + v
    txt = lambda f, v: msg(f, v.encode())
    kind = dict(f32=1, u8=2, i8=3, i16=5, i32=6, f16=10)
    def value(p):
        shape = b"".join(msg(1, num(1, d)) for d in p[2])
        return txt(1, p[0]) + msg(2, msg(1, num(1, kind[p[1]]) + msg(2, shape)))
    attr_i = lambda k, v: msg(5, txt(1, k) + num(3, v) + num(20, 2))
    attr_s = lambda k, v: msg(5, txt(1, k) + txt(4, v) + num(20, 3))
    node = b"".join(txt(1, p[0]) for p in ins) + b"".join(txt(2, p[0]) for p in outs) + txt(3, "npu") + txt(4, "EPContext")
    node += attr_i("main_context", 1) + attr_i("embed_mode", 0) + attr_s("ep_cache_context", rel) + attr_s("source", "TensorNpuG4") + txt(7, "com.microsoft")
    graph = msg(1, node) + txt(2, "npu") + b"".join(msg(11, value(p)) for p in ins) + b"".join(msg(12, value(p)) for p in outs)
    opset = lambda d, v: msg(8, txt(1, d) + num(2, v))
    open(path, "wb").write(num(1, 8) + txt(2, "wrap.py") + msg(7, graph) + opset("", 17) + opset("com.microsoft", 1))


# ---------------------------------------------------------------- FlatBuffers by field number, so no generated code is needed
class FB:
    def __init__(self, size=1024):
        import flatbuffers
        self.b = flatbuffers.Builder(size)
    def text(self, s):
        return self.b.CreateString(s)
    def ints(self, v, size=4):
        self.b.StartVector(size, len(v), size)
        for x in reversed(v):
            self.b.PrependInt32(x) if size == 4 else self.b.PrependInt64(x) if size == 8 else self.b.PrependUint8(x)
        return self.b.EndVector()
    def refs(self, v):
        self.b.StartVector(4, len(v), 4)
        for x in reversed(v):
            self.b.PrependUOffsetTRelative(x)
        return self.b.EndVector()
    def table(self, n, **f):
        """f: r3=offset, i0=int32, b1=byte, q0=int64; the digits are the field number"""
        self.b.StartObject(n)
        for k, v in f.items():
            slot = int(k[1:])
            if k[0] == "r": self.b.PrependUOffsetTRelativeSlot(slot, v, 0)
            elif k[0] == "i": self.b.PrependInt32Slot(slot, v, None)
            elif k[0] == "b": self.b.PrependInt8Slot(slot, v, None)
            else: self.b.PrependInt64Slot(slot, v, None)
        return self.b.EndObject()


# ---------------------------------------------------------------- MNN: Input steps and one Plugin step of type TensorNpuG4
def mnn(path, rel, ins, outs):
    f, kind = FB(), dict(f32=1, i32=3, u8=4, i16=5, i8=6)
    INPUT, PLUGIN = 21, 30        # OpParameter, 1 = QuantizedAdd (schema/default/MNN.fbs)
    OP_INPUT, OP_PLUGIN = 34, 256  # OpType
    names = [p[0] for p in ins + outs]
    for p in ins + outs:
        if p[1] not in kind: raise SystemExit(f"MNN has no tensors of type {p[1]}")
    ops = []
    for k, p in enumerate(ins):
        d = f.ints(p[2]); main = f.table(3, r0=d, i1=kind[p[1]], b2=0)
        o, n = f.ints([k]), f.text(p[0]); ops.append(f.table(9, r2=main, b1=INPUT, r3=n, r4=o, i5=OP_INPUT, b6=0))
    def attr(key, text=None, dims=None, i=0):
        k, r = f.text(key), {}
        if text is not None: r["r0"] = f.text(text)
        if dims is not None:
            d = f.ints(dims); r["r7"] = f.table(5, r1=d)
        return f.table(9, i1=i, r3=k, **r)
    attrs = [attr("program", text=rel)] + [attr(f"out{k}", dims=p[2], i=kind[p[1]]) for k, p in enumerate(outs)]
    t, a = f.text("TensorNpuG4"), f.refs(attrs); main = f.table(2, r0=t, r1=a)
    i, o, n = f.ints(list(range(len(ins)))), f.ints(list(range(len(ins), len(names)))), f.text("npu")
    ops.append(f.table(9, r0=i, r2=main, b1=PLUGIN, r3=n, r4=o, i5=OP_PLUGIN, b6=0))
    ov, tn, on = f.refs(ops), f.refs([f.text(x) for x in names]), f.refs([f.text(p[0]) for p in outs])
    f.b.Finish(f.table(12, r3=ov, r4=on, b6=3, r7=tn, i8=len(names))); open(path, "wb").write(f.b.Output())


# ---------------------------------------------------------------- ExecuTorch: one delegate call, the program in a segment behind the FlatBuffer
def pte(path, blob, ins, outs):
    f, kind = FB(), dict(u8=0, i8=1, i16=2, i32=3, f16=5, f32=6)
    TENSOR, DELEGATE_CALL, SEGMENT = 5, 2, 1
    vals, off = [], 0
    for k, p in enumerate(ins + outs):
        r = {}
        if k >= len(ins):         # outputs live in the method's planned memory, inputs are the caller's
            r["r6"] = f.table(3, i0=1, i1=off, i2=0); off += (math.prod(p[2]) * SIZE[p[1]] + 63) // 64 * 64
        s, d = f.ints(p[2]), f.ints(list(range(len(p[2]))), 1)
        t = f.table(10, b0=kind[p[1]], r2=s, r3=d, **r); vals.append(f.table(2, b0=TENSOR, r1=t))
    n_in, n = len(ins), len(vals)
    args = f.ints(list(range(n))); call = f.table(3, i0=0, r1=args); instr = f.refs([f.table(2, b0=DELEGATE_CALL, r1=call)])
    ci, co = f.ints(list(range(n_in))), f.ints(list(range(n_in, n))); chain = f.refs([f.table(4, r0=ci, r1=co, r2=instr)])
    ident, data = f.text("TensorNpuG4"), f.table(2, b0=SEGMENT, i1=0); delegates = f.refs([f.table(3, r0=ident, r1=data)])
    e1, e2 = f.text(""), f.text(""); meta = f.table(2, r0=e1, r1=e2)
    vv, pi, po, nm = f.refs(vals), f.ints(list(range(n_in))), f.ints(list(range(n_in, n))), f.text("forward")
    ops, sizes = f.refs([]), f.ints([0, off], 8)
    plan = f.refs([f.table(10, r0=nm, r1=meta, r2=vv, r3=pi, r4=po, r5=chain, r6=ops, r7=delegates, r8=sizes)])
    seg = f.refs([f.table(2, q0=0, q1=len(blob))]); o0 = f.ints([0], 8); none = f.table(2, i0=0, r1=o0)      # no constants
    f.b.Finish(f.table(8, i0=0, r1=plan, r4=seg, r5=none), file_identifier=b"ET12"); fb = bytes(f.b.Output())
    pad = lambda x, a: x + b"\0" * (-len(x) % a)
    size = len(fb) + 32; base = (size + 4095) // 4096 * 4096      # extended header, then the segment on a page of its own
    head = b"eh00" + struct.pack("<IQQQ", 32, size, base, len(blob))
    out = struct.pack("<I", struct.unpack_from("<I", fb)[0] + 32) + fb[4:8] + head + fb[8:]
    with open(path, "wb") as o: o.write(pad(out, 4096)); o.write(blob)


def port(s):
    n, t, d = s.rsplit(":", 2)
    if t not in TYPES: raise SystemExit(f"type {t}: one of {' '.join(TYPES)}")
    return n, t, [int(x) for x in d.split(",")]


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("program"); a.add_argument("--in", dest="ins", action="append", type=port); a.add_argument("--out", dest="outs", action="append", type=port)
    a.add_argument("--onnx"); a.add_argument("--mnn"); a.add_argument("--pte"); a = a.parse_args()
    blob = open(a.program, "rb").read()
    ins, outs = tflite_io(blob) if blob[4:8] == b"TFL3" else (a.ins, a.outs)
    if not ins or not outs: raise SystemExit("a bare .dgc0 needs --in and --out")
    for p in (a.onnx, a.mnn):
        if p and os.path.dirname(os.path.abspath(p)) != os.path.dirname(os.path.abspath(a.program)): print(f"note: {p} looks for {os.path.basename(a.program)} in its own folder")
    if a.onnx: onnx(a.onnx, os.path.basename(a.program), ins, outs)
    if a.mnn: mnn(a.mnn, os.path.basename(a.program), ins, outs)
    if a.pte: pte(a.pte, blob, ins, outs)
    for t, l in (("in ", ins), ("out", outs)):
        for p in l: print(t, *p)
