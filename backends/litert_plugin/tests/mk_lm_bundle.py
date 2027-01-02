# TEST TOOL: makes the three model files and the metadata of a LiteRT-LM bundle whose language model is ONE NPU program of ours (lm_pack.py + G6_TACHYON_DUMP), then calls litert-lm-builder.
# usage: mk_lm_bundle.py PROGRAM(cont.bin) STATE_VALUES WORDS CONTEXT TOKENIZER.json OUT_DIR
# The names are what LiteRT-LM's NPU executor looks for (public source, commit fe606889e277, runtime/executor/npu; read, see INT1_LOG.md step 13):
#   main model: signatures prefill_1 and decode; inputs embeddings, kv_cache_v_0 (kept between calls, zeroed by the executor), pos_emb_cos; output kv_slice_v_0 (prefill, not used) or logits (decode)
#   embedder: token_ids (int32) -> embeddings; here only the word's number as a float, the program looks the word up on the NPU
#   aux: rope signatures input_pos (int32) -> pos_emb_cos, here only the position as a float; mask and cache-update signatures have to exist, they do nothing the program needs
import sys, os, subprocess, flatbuffers, tflite as t, numpy as np
from flatbuffers import flexbuffers
prog, state, words, ctx, tok, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], sys.argv[6]; os.makedirs(out, exist_ok=True)
F32, I32, CAST, RESHAPE = t.TensorType.FLOAT32, t.TensorType.INT32, 53, 22
def model(graphs, custom=None, stamp=False, more=()):
    # more: [(signature, subgraph, {output name: tensor})]: one more signature for a subgraph that is there already, with other names for its outputs
    # graphs: [(signature, tensors [(name, type, shape, constant or None)], inputs [i], outputs [i], ops [(code, ins, outs, custom options or None)])]
    b = flatbuffers.Builder(4096)
    def ivec(start, vals):
        start(b, len(vals))
        for v in reversed(vals): b.PrependInt32(v)
        return b.EndVector()
    def ovec(start, offs):
        start(b, len(offs))
        for o in reversed(offs): b.PrependUOffsetTRelative(o)
        return b.EndVector()
    datas = [None, None] + ([b'Google'.ljust(125, b'\0') + b'Tensor_G6'.ljust(125, b'\0')] if stamp else []); codes = []; sgs = []; sigs = []
    def code(c):
        if c not in codes: codes.append(c)
        return codes.index(c)
    for gi, (key, tensors, gin, gout, ops) in enumerate(graphs):
        ts = []
        for name, ty, shape, const in tensors:
            bi = 1 if const is None else len(datas)
            if const is not None: datas.append(const)
            n = b.CreateString(name); s = ivec(t.TensorStartShapeVector, shape); t.TensorStart(b); t.TensorAddShape(b, s); t.TensorAddType(b, ty); t.TensorAddBuffer(b, bi); t.TensorAddName(b, n); ts.append(t.TensorEnd(b))
        os_ = []
        for c, oi, oo, opts in ops:
            o = b.CreateByteVector(opts) if opts is not None else None; vi = ivec(t.OperatorStartInputsVector, oi); vo = ivec(t.OperatorStartOutputsVector, oo)
            t.OperatorStart(b); t.OperatorAddOpcodeIndex(b, code(c)); t.OperatorAddInputs(b, vi); t.OperatorAddOutputs(b, vo)
            if o is not None: t.OperatorAddCustomOptions(b, o)
            os_.append(t.OperatorEnd(b))
        tv = ovec(t.SubGraphStartTensorsVector, ts); vi = ivec(t.SubGraphStartInputsVector, gin); vo = ivec(t.SubGraphStartOutputsVector, gout); ov = ovec(t.SubGraphStartOperatorsVector, os_); gn = b.CreateString(key)
        t.SubGraphStart(b); t.SubGraphAddTensors(b, tv); t.SubGraphAddInputs(b, vi); t.SubGraphAddOutputs(b, vo); t.SubGraphAddOperators(b, ov); t.SubGraphAddName(b, gn); sgs.append(t.SubGraphEnd(b))
        def tmap(i): n = b.CreateString(tensors[i][0]); t.TensorMapStart(b); t.TensorMapAddName(b, n); t.TensorMapAddTensorIndex(b, i); return t.TensorMapEnd(b)
        mi = ovec(t.SignatureDefStartInputsVector, [tmap(i) for i in gin]); mo = ovec(t.SignatureDefStartOutputsVector, [tmap(i) for i in gout]); k = b.CreateString(key)
        t.SignatureDefStart(b); t.SignatureDefAddInputs(b, mi); t.SignatureDefAddOutputs(b, mo); t.SignatureDefAddSignatureKey(b, k); t.SignatureDefAddSubgraphIndex(b, gi); sigs.append(t.SignatureDefEnd(b))
    for key, gi, outs in more:
        tensors, gin = graphs[gi][1], graphs[gi][2]
        def tmap2(name, i): n = b.CreateString(name); t.TensorMapStart(b); t.TensorMapAddName(b, n); t.TensorMapAddTensorIndex(b, i); return t.TensorMapEnd(b)
        mi = ovec(t.SignatureDefStartInputsVector, [tmap2(tensors[i][0], i) for i in gin]); mo = ovec(t.SignatureDefStartOutputsVector, [tmap2(n, i) for n, i in outs.items()]); k = b.CreateString(key)
        t.SignatureDefStart(b); t.SignatureDefAddInputs(b, mi); t.SignatureDefAddOutputs(b, mo); t.SignatureDefAddSignatureKey(b, k); t.SignatureDefAddSubgraphIndex(b, gi); sigs.append(t.SignatureDefEnd(b))
    ocs = []
    for c in codes:
        cc = b.CreateString(custom) if c == 32 else None; t.OperatorCodeStart(b); t.OperatorCodeAddDeprecatedBuiltinCode(b, c); t.OperatorCodeAddBuiltinCode(b, c)
        if cc is not None: t.OperatorCodeAddCustomCode(b, cc)
        t.OperatorCodeAddVersion(b, 1); ocs.append(t.OperatorCodeEnd(b))
    bufs = []
    for d in datas:
        dv = b.CreateByteVector(d) if d else None; t.BufferStart(b)
        if dv is not None: t.BufferAddData(b, dv)
        bufs.append(t.BufferEnd(b))
    md = None
    if stamp: mn = b.CreateString('LiteRtStamp'); t.MetadataStart(b); t.MetadataAddName(b, mn); t.MetadataAddBuffer(b, 2); md = t.MetadataEnd(b)
    ocv = ovec(t.ModelStartOperatorCodesVector, ocs); sgv = ovec(t.ModelStartSubgraphsVector, sgs); bv = ovec(t.ModelStartBuffersVector, bufs); sv = ovec(t.ModelStartSignatureDefsVector, sigs); mv = ovec(t.ModelStartMetadataVector, [md]) if md is not None else None
    t.ModelStart(b); t.ModelAddVersion(b, 3); t.ModelAddOperatorCodes(b, ocv); t.ModelAddSubgraphs(b, sgv); t.ModelAddBuffers(b, bv)
    if mv is not None: t.ModelAddMetadata(b, mv)
    t.ModelAddSignatureDefs(b, sv); b.Finish(t.ModelEnd(b), b'TFL3'); return bytes(b.Output())
shape = lambda *d: np.array(d, np.int32).tobytes()
def cast(key, inputs, used, out_name, out_shape):        # int32 inputs; tensor `used` as a float in the shape out_shape
    ts = [(n, I32, s, None) for n, s in inputs] + [('as_float', F32, inputs[used][1], None), ('shape', I32, [len(out_shape)], shape(*out_shape)), (out_name, F32, out_shape, None)]; k = len(inputs)
    return (key, ts, list(range(k)), [k + 2], [(CAST, [used], [k], None), (RESHAPE, [k, k + 1], [k + 2], None)])
P = int(os.environ.get('LM_BATCH', '1'))      # LM_BATCH=T: the program file has a second entry (f1) that reads T words per call; the prompt is then read in chunks of T (prefill_T), answers are written with the entry f0
open(out + '/embedder.tflite', 'wb').write(model([cast('prefill_embedder_%d' % P, [('token_ids', [1, P])], 0, 'embeddings', [1, P, 1]), cast('decode_embedder', [('token_ids', [1, 1])], 0, 'embeddings', [1, 1, 1])]))
aux = [cast('prefill_rope_%d' % P, [('input_pos', [P])], 0, 'pos_emb_cos', [1, P]), cast('decode_rope', [('input_pos', [1])], 0, 'pos_emb_cos', [1, 1])]
aux += [cast('prefill_mask_%d' % P, [('time_step', [1]), ('input_tokens', [1, P])], 1, 'mask_global', [1, 1, 1, P]), cast('decode_mask', [('time_step', [1]), ('input_tokens', [1, 1])], 1, 'mask_global', [1, 1, 1, 1])]
aux += [cast('prefill_cache_update_%d' % P, [('input_pos', [P])], 0, 'not_used', [1, P]), cast('decode_cache_update', [('input_pos', [1])], 0, 'not_used', [1, 1])]
open(out + '/aux.tflite', 'wb').write(model(aux))
progs = prog.split(',')      # several program files = a model as a row of programs (lm_pack.py): they run one after the other on the same state
sizes = [os.path.getsize(q) for q in progs] if not os.environ.get('LM_MAIN') else [0]
def main(base):
    n = len(progs); offs = [base]
    for z in sizes[:-1]: offs.append(offs[-1] + z + (-z % 4096))
    def opt(k, name='subgraph_0_fn'):
        fb = flexbuffers.Builder(force_min_bit_width=flexbuffers.BitWidth.W64)
        with fb.Map():
            fb.Key('bytecode_offset'); fb.UInt(offs[k]); fb.Key('bytecode_size'); fb.UInt(sizes[k]); fb.Key('name'); fb.String(name)
        return bytes(fb.Finish())
    def g(key, res, T=1, name='subgraph_0_fn'):      # op k: [the word or what op k - 1 gave out, the state, the position] -> one number for the next op, or the result
        ts = [('embeddings', F32, [1, T, 1], None), ('kv_cache_v_0', F32, [1, state], None), ('pos_emb_cos', F32, [1, T], None)] + [('next_%d' % k, F32, [1, 1], None) for k in range(n - 1)] + [(res, F32, [1, 1, words], None)]
        return (key, ts, [0, 1, 2], [2 + n], [(32, [0 if k == 0 else 2 + k, 1, 2], [3 + k], opt(k, name)) for k in range(n)])
    if P > 1: assert n == 1; return model([g('decode', 'logits', 1, 'f0'), g('prefill_%d' % P, 'kv_slice_v_0', P, 'f1')], 'DISPATCH_OP', True)      # two entries of one program file (same bytes, one copy of the weights): f0 = one word, f1 = P words
    if os.environ.get('LM_ONE') or n > 1: return model([g('decode', 'logits')], 'DISPATCH_OP', True, [('prefill_1', 0, {'kv_slice_v_0': 2 + n})])      # ONE graph in the file, both signatures use it, so every program is loaded once (a large model would not fit twice)
    return model([g('prefill_1', 'kv_slice_v_0'), g('decode', 'logits')], 'DISPATCH_OP', True)      # both signatures run the same program: its bytes are in the file once
if os.environ.get('LM_MAIN'): os.replace(os.environ['LM_MAIN'], out + '/main.tflite') if os.environ['LM_MAIN'] != out + '/main.tflite' else None      # a main model made earlier (only the metadata changes)
else:
    w = main(0); pad = -len(w) % 4096; w2 = main(len(w) + pad); assert len(w2) == len(w)
    with open(out + '/main.tflite', 'wb') as f:
        f.write(w2 + b'\0' * pad)
        for q, z in zip(progs, sizes):
            with open(q, 'rb') as p:
                while True:
                    c = p.read(1 << 24)
                    if not c: break
                    f.write(c)
            f.write(b'\0' * (-z % 4096))
# The chat template: a file (LM_TEMPLATE; tests/bonsai_chat.jinja is Bonsai's own template, adapted for LiteRT-LM) or plain ChatML. LM_THINKING=1: the template has a thinking switch (enable_thinking);
# LM_CHANNELS=1: also tell LiteRT-LM that <think>..</think> is a reasoning channel
TEMPLATE = open(os.environ['LM_TEMPLATE']).read() if os.environ.get('LM_TEMPLATE') else r"""{%- for message in messages -%}{{- '<|im_start|>' + message.role + '\n' -}}{%- if message.content is string -%}{{- message.content -}}{%- else -%}{%- for part in message.content -%}{%- if part.type == 'text' -%}{{- part.text -}}{%- endif -%}{%- endfor -%}{%- endif -%}{{- '<|im_end|>\n' -}}{%- endfor -%}{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n<think>\n\n</think>\n\n' -}}{%- endif -%}"""
esc = lambda x: x.replace('\\', '\\\\').replace('"', '\\"').replace('\n', '\\n')
stops = os.environ.get('LM_STOPS', '151645,151643').split(','); k_, p_, t_ = os.environ.get('LM_SAMPLER', '20,0.85,0.5').split(',')      # defaults: Bonsai 1.7B (Qwen3's words, its GGUF's sampling values)
meta = ''.join('stop_tokens { token_ids { ids: %s } }\n' % x for x in stops) + 'max_num_tokens: %d\nllm_model_type { generic_model { } }\nsampler_params { type: TOP_P k: %s p: %s temperature: %s }\njinja_prompt_template: "%s"\n' % (ctx, k_, p_, t_, esc(TEMPLATE))      # sampler: the GGUF's own general.sampling.* values
if os.environ.get('LM_THINKING'): meta += 'supports_thinking: true\n'
if os.environ.get('LM_CHANNELS'): meta += 'channels { channel_name: "thought" start: "<think>" end: "</think>" is_reasoning_channel: true }\n'
open(out + '/llm_metadata.textproto', 'w').write(meta)
open(out + '/executor_metadata.binarypb', 'wb').write(bytes([0x12, 0x06, 0x08, 0x01, 0x18, 0x01, 0x28, 0x01]))      # also enable_neon_for_npu_greedy_sampling (1) and enable_npu_non_greedy_sampling (5), so the sampler settings above are used where the runtime can;      # llm_npu_executor_metadata { use_hw_cache_update_for_npu: true }: the executor's own code handles the caches, and with our names it finds nothing to copy
cmd = ['litert-lm-builder', 'llm_metadata', '--path', out + '/llm_metadata.textproto', 'executor_metadata', '--path', out + '/executor_metadata.binarypb', 'hf_tokenizer', '--path', tok,
       'tflite_model', '--path', out + '/main.tflite', '--model_type', 'prefill_decode', '--backend_constraint', 'npu', 'tflite_model', '--path', out + '/embedder.tflite', '--model_type', 'embedder',
       'tflite_model', '--path', out + '/aux.tflite', '--model_type', 'aux', 'output', '--path', out + '/%s_int1_ctx%d_Tensor_G6.litertlm' % (os.environ.get('LM_NAME', 'Bonsai-1.7B'), ctx)]
print(' '.join(cmd)); subprocess.check_call(cmd)
