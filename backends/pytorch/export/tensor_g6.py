"""torch.compile(model, backend=tensor_g6, fullgraph=True): the whole model as one call on the Pixel 11's NPU.
PyTorch takes the model apart, g6_graph.c (C) turns the steps into one step list for the NPU. Python is only here because PyTorch is Python; models that were
written out once (write_model) run from C without it. Matrices are stored in 4 bits, one step size per row. A step that is not built for the NPU is an error.
Environment: G6_GRAPH_LIB (libg6graph.so), G6_GRAPH_P0 (p0.bin), both from build.sh, and G6_GRAPH_SHELL (kernels/exprot_m16)."""
import atexit, ctypes as C, json, os, shutil, tempfile
import torch
_lib = _dev = None

def write_model(gm, example_inputs, folder, is_weight, key=False):
    ep = torch.export.export(gm, tuple(example_inputs), strict=False).run_decompositions(); names, sig = [], ep.graph_signature; state = dict(ep.state_dict); state.update(ep.constants or {})
    out, pos, us, order = [], 0, 0, []
    enc = lambda a: {'n': a.name} if isinstance(a, torch.fx.Node) else [enc(i) for i in a] if isinstance(a, (list, tuple)) else a if isinstance(a, (int, float, bool, str, type(None))) else str(a)
    with open(os.path.join(folder, 'w.bin'), 'wb') as f:
        def put(t):
            nonlocal pos
            if not t.is_floating_point(): raise RuntimeError('tensor_g6: only float values for now, not ' + str(t.dtype))
            a = t.detach().contiguous().to(torch.float32).numpy().ravel(); f.write(a.tobytes()); pos += a.size; return pos - a.size
        for n in ep.graph.nodes:
            if n.op == 'placeholder':
                own = sig.inputs_to_parameters.get(n.name) or sig.inputs_to_buffers.get(n.name) or sig.inputs_to_lifted_tensor_constants.get(n.name)
                if own: t = state[own]; out.append(['param', n.name, list(t.shape), put(t)]); continue
                t = example_inputs[us]
                if is_weight(us, t): out.append(['param', n.name, list(t.shape), put(t)])
                else: out.append(['input', n.name, len(order), list(t.shape), put(t)]); order.append(us)
                us += 1
            elif n.op == 'call_function': out.append(['op', n.name, str(n.target).replace('aten.', ''), enc(n.args), {k: enc(v) for k, v in n.kwargs.items()}, list(n.meta['val'].shape)])
            elif n.op == 'output': out.append(['out', enc(n.args[0])]); shape = list(n.args[0][0].meta['val'].shape)
    with open(os.path.join(folder, 'g.json'), 'w') as f: json.dump(out, f)
    return order, shape

def _open():
    global _lib, _dev
    if _dev: return
    _lib = C.CDLL(os.environ['G6_GRAPH_LIB']); p = C.c_void_p; z = C.POINTER(C.c_size_t)
    for n, r, a in (('g6_open', p, [C.c_int]), ('g6_graph_open', p, [p, C.c_char_p, C.c_char_p, C.c_char_p, C.c_int]), ('g6_graph_input', p, [p, C.c_int, z]), ('g6_graph_run', C.c_int, [p]), ('g6_graph_output', p, [p, z]), ('g6_graph_error', C.c_char_p, []), ('g6_graph_close', None, [p])): f = getattr(_lib, n); f.restype = r; f.argtypes = a
    _dev = _lib.g6_open(6)
    if not _dev: raise RuntimeError('tensor_g6: the NPU cannot be opened')

def _build(gm, example_inputs):
    _open(); d = tempfile.mkdtemp(prefix='g6graph')
    try:
        order, shape = write_model(gm, example_inputs, d, lambda i, t: isinstance(t, torch.nn.Parameter))
        g = _lib.g6_graph_open(_dev, os.environ['G6_GRAPH_SHELL'].encode(), os.environ['G6_GRAPH_P0'].encode(), d.encode(), 0)
        if not g: raise RuntimeError('tensor_g6: ' + _lib.g6_graph_error().decode())
    finally: shutil.rmtree(d, ignore_errors=True)
    return g, order, shape

def tensor_g6(gm, example_inputs):
    # The weights are packed into the NPU program. PyTorch hands them over with every call and keeps ONE compiled graph for all modules of the same shape (the layers of a model), so every set of weights gets its own program.
    # A set is told apart by where its weights lie and by PyTorch's count of in-place changes (not counted: changes through .data). The set is held on to, so its memory cannot become another module's. At most G6_GRAPH_SETS (64) sets, the longest unused goes first.
    fixed = [i for i, t in enumerate(example_inputs) if isinstance(t, torch.nn.Parameter)]; most = max(1, int(os.environ.get('G6_GRAPH_SETS', '64'))); sets = {}; n = C.c_size_t()
    def which(a): return tuple((a[i].data_ptr(), a[i]._version) for i in fixed)
    def get(a):
        k = which(a); e = sets.pop(k, None)
        if e is None:
            for old in [o for o in sets if [q[0] for q in o] == [q[0] for q in k]]: _lib.g6_graph_close(sets.pop(old)[0])   # the same weights before they were changed
            while len(sets) >= most: _lib.g6_graph_close(sets.pop(next(iter(sets)))[0])
            e = _build(gm, [torch.nn.Parameter(t, requires_grad=False) if i in fixed and not isinstance(t, torch.nn.Parameter) else t for i, t in enumerate(a)]) + ([a[i] for i in fixed],)
        sets[k] = e; return e                         # the last one used stands last
    def run(*args):
        g, order, shape, _ = get(args)
        for k, i in enumerate(order):
            t = args[i].detach().contiguous().to(torch.float32); at = _lib.g6_graph_input(g, k, C.byref(n))
            if t.numel() != n.value: raise RuntimeError('tensor_g6: input %d has another size than when compiling' % k)
            C.memmove(at, t.numpy().ctypes.data, n.value * 4)
        if _lib.g6_graph_run(g): raise RuntimeError('tensor_g6: ' + _lib.g6_graph_error().decode())
        y = _lib.g6_graph_output(g, C.byref(n)); return (torch.frombuffer(bytearray(C.string_at(y, n.value * 4)), dtype=torch.float32).reshape(shape),)
    get(example_inputs); atexit.register(lambda: [_lib.g6_graph_close(e[0]) for e in sets.values()] and sets.clear()); return run
