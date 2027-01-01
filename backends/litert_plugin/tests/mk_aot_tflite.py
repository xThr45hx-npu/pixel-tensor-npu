# TEST ONLY. Wraps a ready-made NPU program as a LiteRT model that is compiled ahead of time, so that an unchanged LiteRT runs it with Google's dispatch library alone.
# The layout is LiteRT's own, from its public source (github.com/google-ai-edge/LiteRT, Apache-2.0):
#   litert/core/dispatch_op_schema.cc : a custom step "DISPATCH_OP" whose options are a flexbuffer map, 64 bits wide, with bytecode_size, bytecode_offset and name
#   litert/core/build_stamp.h         : metadata "LiteRtStamp" = the chip maker and the chip, each up to 124 characters and a zero
# The program's bytes follow the model and are not looked into here. Ours come from the engine: G6_TACHYON_DUMP=FILE writes what it hands to Google's service.
# usage: mk_aot_tflite.py PROGRAM INPUT_VALUES OUTPUT_VALUES OUT.tflite [ENTRY]     (one f32 input x [1, INPUT_VALUES], one f32 output y [1, OUTPUT_VALUES])
import sys, flatbuffers, tflite as t
from flatbuffers import flexbuffers
cont, nin, nout, path = open(sys.argv[1], 'rb').read(), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
entry = sys.argv[5] if len(sys.argv) > 5 else 'subgraph_0_fn'
def build(offset):
    b = flatbuffers.Builder(2048)
    def ivec(start, vals):
        start(b, len(vals))
        for v in reversed(vals): b.PrependInt32(v)
        return b.EndVector()
    def ovec(start, offs):
        start(b, len(offs))
        for o in reversed(offs): b.PrependUOffsetTRelative(o)
        return b.EndVector()
    def tensor(name, shape):
        n = b.CreateString(name); s = ivec(t.TensorStartShapeVector, shape); t.TensorStart(b); t.TensorAddShape(b, s); t.TensorAddType(b, t.TensorType.FLOAT32); t.TensorAddBuffer(b, 1); t.TensorAddName(b, n); return t.TensorEnd(b)
    def buf(data):
        d = b.CreateByteVector(data) if data else None; t.BufferStart(b)
        if d is not None: t.BufferAddData(b, d)
        return t.BufferEnd(b)
    fb = flexbuffers.Builder(force_min_bit_width=flexbuffers.BitWidth.W64)
    with fb.Map():
        fb.Key('bytecode_offset'); fb.UInt(offset); fb.Key('bytecode_size'); fb.UInt(len(cont)); fb.Key('name'); fb.String(entry)
    opts = b.CreateByteVector(bytes(fb.Finish()))
    stamp = b'Google'.ljust(125, b'\0') + b'Tensor_G6'.ljust(125, b'\0')
    bufs = [buf(None), buf(None), buf(stamp)]
    ts = [tensor('x', [1, nin]), tensor('y', [1, nout])]
    cc = b.CreateString('DISPATCH_OP'); t.OperatorCodeStart(b); t.OperatorCodeAddDeprecatedBuiltinCode(b, 32); t.OperatorCodeAddBuiltinCode(b, t.BuiltinOperator.CUSTOM); t.OperatorCodeAddCustomCode(b, cc); t.OperatorCodeAddVersion(b, 1); oc = t.OperatorCodeEnd(b)
    oi = ivec(t.OperatorStartInputsVector, [0]); oo = ivec(t.OperatorStartOutputsVector, [1])
    t.OperatorStart(b); t.OperatorAddOpcodeIndex(b, 0); t.OperatorAddInputs(b, oi); t.OperatorAddOutputs(b, oo); t.OperatorAddCustomOptions(b, opts); op = t.OperatorEnd(b)
    tv = ovec(t.SubGraphStartTensorsVector, ts); gi = ivec(t.SubGraphStartInputsVector, [0]); go = ivec(t.SubGraphStartOutputsVector, [1]); ov = ovec(t.SubGraphStartOperatorsVector, [op]); gn = b.CreateString('main')
    t.SubGraphStart(b); t.SubGraphAddTensors(b, tv); t.SubGraphAddInputs(b, gi); t.SubGraphAddOutputs(b, go); t.SubGraphAddOperators(b, ov); t.SubGraphAddName(b, gn); sg = t.SubGraphEnd(b)
    def tmap(name, idx): n = b.CreateString(name); t.TensorMapStart(b); t.TensorMapAddName(b, n); t.TensorMapAddTensorIndex(b, idx); return t.TensorMapEnd(b)
    mi = ovec(t.SignatureDefStartInputsVector, [tmap('x', 0)]); mo = ovec(t.SignatureDefStartOutputsVector, [tmap('y', 1)]); key = b.CreateString('serving_default')
    t.SignatureDefStart(b); t.SignatureDefAddInputs(b, mi); t.SignatureDefAddOutputs(b, mo); t.SignatureDefAddSignatureKey(b, key); t.SignatureDefAddSubgraphIndex(b, 0); sd = t.SignatureDefEnd(b)
    mn = b.CreateString('LiteRtStamp'); t.MetadataStart(b); t.MetadataAddName(b, mn); t.MetadataAddBuffer(b, 2); md = t.MetadataEnd(b)
    ocv = ovec(t.ModelStartOperatorCodesVector, [oc]); sgv = ovec(t.ModelStartSubgraphsVector, [sg]); bv = ovec(t.ModelStartBuffersVector, bufs); sv = ovec(t.ModelStartSignatureDefsVector, [sd]); mv = ovec(t.ModelStartMetadataVector, [md])
    t.ModelStart(b); t.ModelAddVersion(b, 3); t.ModelAddOperatorCodes(b, ocv); t.ModelAddSubgraphs(b, sgv); t.ModelAddBuffers(b, bv); t.ModelAddMetadata(b, mv); t.ModelAddSignatureDefs(b, sv); m = t.ModelEnd(b)
    b.Finish(m, b'TFL3'); return bytes(b.Output())
w = build(0); pad = (-len(w)) % 16; w2 = build(len(w) + pad); assert len(w2) == len(w), (len(w), len(w2))
open(path, 'wb').write(w2 + b'\0' * pad + cont); print('wrote', path, ':', len(w2) + pad, 'B of wrapper +', len(cont), 'B of program =', len(w2) + pad + len(cont))
