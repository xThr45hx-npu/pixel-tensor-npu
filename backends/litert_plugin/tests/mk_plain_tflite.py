# TEST ONLY. A plain .tflite with one PAD (or SLICE) step from x [1, NIN] to y [1, NOUT], f32, with a signature. With g6serve_plugin.c LiteRT replaces that step by a ready-made NPU program.
# usage: mk_plain_tflite.py NIN NOUT OUT.tflite
import sys, struct, flatbuffers, tflite as t
nin, nout, path = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
b = flatbuffers.Builder(4096)
def ivec(start, vals):
    start(b, len(vals))
    for v in reversed(vals): b.PrependInt32(v)
    return b.EndVector()
def tensor(name, shape, typ, buf):
    n = b.CreateString(name); s = ivec(t.TensorStartShapeVector, shape); t.TensorStart(b); t.TensorAddShape(b, s); t.TensorAddType(b, typ); t.TensorAddBuffer(b, buf); t.TensorAddName(b, n); return t.TensorEnd(b)
pad = nout >= nin
const = struct.pack('<4i', 0, 0, 0, nout - nin) if pad else struct.pack('<2i', 0, 0)
const2 = None if pad else struct.pack('<2i', 1, nout)
def buf(data):
    d = b.CreateByteVector(data) if data else None; t.BufferStart(b)
    if d is not None: t.BufferAddData(b, d)
    return t.BufferEnd(b)
bufs = [buf(None), buf(const)] + ([buf(const2)] if const2 else [])
tx = tensor('x', [1, nin], t.TensorType.FLOAT32, 0)
tc = tensor('c', [2, 2] if pad else [2], t.TensorType.INT32, 1)
ty = tensor('y', [1, nout], t.TensorType.FLOAT32, 0)
ts = [tx, tc, ty]
if not pad: ts.append(tensor('c2', [2], t.TensorType.INT32, 2))
code = t.BuiltinOperator.PAD if pad else t.BuiltinOperator.SLICE
t.OperatorCodeStart(b); t.OperatorCodeAddDeprecatedBuiltinCode(b, code); t.OperatorCodeAddBuiltinCode(b, code); t.OperatorCodeAddVersion(b, 1); oc = t.OperatorCodeEnd(b)
if pad: t.PadOptionsStart(b); opt = t.PadOptionsEnd(b); ot = t.BuiltinOptions.PadOptions
else: t.SliceOptionsStart(b); opt = t.SliceOptionsEnd(b); ot = t.BuiltinOptions.SliceOptions
oi = ivec(t.OperatorStartInputsVector, [0, 1] if pad else [0, 1, 3]); oo = ivec(t.OperatorStartOutputsVector, [2])
t.OperatorStart(b); t.OperatorAddOpcodeIndex(b, 0); t.OperatorAddInputs(b, oi); t.OperatorAddOutputs(b, oo); t.OperatorAddBuiltinOptionsType(b, ot); t.OperatorAddBuiltinOptions(b, opt); op = t.OperatorEnd(b)
def ovec(start, offs):
    start(b, len(offs))
    for o in reversed(offs): b.PrependUOffsetTRelative(o)
    return b.EndVector()
tv = ovec(t.SubGraphStartTensorsVector, ts); gi = ivec(t.SubGraphStartInputsVector, [0]); go = ivec(t.SubGraphStartOutputsVector, [2]); ov = ovec(t.SubGraphStartOperatorsVector, [op]); gn = b.CreateString('main')
t.SubGraphStart(b); t.SubGraphAddTensors(b, tv); t.SubGraphAddInputs(b, gi); t.SubGraphAddOutputs(b, go); t.SubGraphAddOperators(b, ov); t.SubGraphAddName(b, gn); sg = t.SubGraphEnd(b)
def tmap(name, idx): n = b.CreateString(name); t.TensorMapStart(b); t.TensorMapAddName(b, n); t.TensorMapAddTensorIndex(b, idx); return t.TensorMapEnd(b)
mi = ovec(t.SignatureDefStartInputsVector, [tmap('x', 0)]); mo = ovec(t.SignatureDefStartOutputsVector, [tmap('y', 2)]); key = b.CreateString('serving_default')
t.SignatureDefStart(b); t.SignatureDefAddInputs(b, mi); t.SignatureDefAddOutputs(b, mo); t.SignatureDefAddSignatureKey(b, key); t.SignatureDefAddSubgraphIndex(b, 0); sd = t.SignatureDefEnd(b)
ocv = ovec(t.ModelStartOperatorCodesVector, [oc]); sgv = ovec(t.ModelStartSubgraphsVector, [sg]); bv = ovec(t.ModelStartBuffersVector, bufs); sv = ovec(t.ModelStartSignatureDefsVector, [sd]); desc = b.CreateString('g6 plain test')
t.ModelStart(b); t.ModelAddVersion(b, 3); t.ModelAddOperatorCodes(b, ocv); t.ModelAddSubgraphs(b, sgv); t.ModelAddDescription(b, desc); t.ModelAddBuffers(b, bv); t.ModelAddSignatureDefs(b, sv); m = t.ModelEnd(b)
b.Finish(m, b'TFL3'); open(path, 'wb').write(b.Output()); print('wrote', path, len(b.Output()), 'B:', 'PAD' if pad else 'SLICE', nin, '->', nout)
