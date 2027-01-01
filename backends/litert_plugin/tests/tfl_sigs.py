# TEST ONLY: tfl_sigs.py FILE.tflite -> its signatures with tensor names, types and shapes, and the operators of each subgraph
import sys, tflite, collections
b = open(sys.argv[1], 'rb').read(); m = tflite.Model.GetRootAsModel(b, 0); T = {v: k for k, v in vars(tflite.TensorType).items() if not k.startswith('_')}; O = {v: k for k, v in vars(tflite.BuiltinOperator).items() if not k.startswith('_')}
for i in range(m.SignatureDefsLength()):
    s = m.SignatureDefs(i); g = m.Subgraphs(s.SubgraphIndex())
    def t(x): q = g.Tensors(x.TensorIndex()); return '%s %s %s' % (x.Name().decode(), T[q.Type()], list(q.ShapeAsNumpy()) if q.ShapeLength() else [])
    ops = collections.Counter(O.get(m.OperatorCodes(g.Operators(k).OpcodeIndex()).BuiltinCode(), '?') for k in range(g.OperatorsLength()))
    print('signature', s.SignatureKey().decode(), '(subgraph %d)' % s.SubgraphIndex()); print('   in :', '; '.join(t(s.Inputs(k)) for k in range(s.InputsLength()))[:1500]); print('   out:', '; '.join(t(s.Outputs(k)) for k in range(s.OutputsLength()))[:900]); print('   ops:', dict(ops))
