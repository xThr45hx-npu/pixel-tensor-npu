# TEST TOOL: makes the programs of a language model for the LM loop (kernels/jit/jit_p0.c, G6_LM) out of what G6_GRAPH_EXPORT wrote.
# usage: lm_pack.py EXPORT/gONE[,EXPORT/gMANY] EXPORT/p1.bin P0_LM.bin OUT_DIR [LIMIT_BYTES]
#   gONE: the graph for one word; gMANY (optional): the graph for T words at once (for reading a prompt in chunks). Both must come from one export run (same caches, same kept places).
#   -> OUT_DIR/p1_<piece>.bin (headers + the lists in piece 0 + that piece of the packed weights), OUT_DIR/l<list>p<piece>/{desc.bin,p0.bin,p2.bin,p1.bin -> ../p1_<piece>.bin}, OUT_DIR/lm.txt
# A piece holds at most LIMIT_BYTES of weights (default 1.9e9: one program file cannot carry more than 2 GB). More than one piece needs the weights in the order of their use: export with G6_GRAPH_LAY=use.
# Inputs of a graph, as llama.cpp gives them: word, position, key row, value row, mask, result row - or, for models that count positions in four parts: word, state cell, positions [part][word], key row, value row, mask, result row.
import sys, os, struct, shutil, subprocess
gs, p1, p0, out = sys.argv[1].split(','), sys.argv[2], sys.argv[3], sys.argv[4]; limit = float(sys.argv[5]) if len(sys.argv) > 5 else 1.9e9; os.makedirs(out, exist_ok=True); here = os.path.dirname(os.path.abspath(__file__))
WORD, POS, ZERO, ROW, LAST = 0, 1, 2, 3, 4; RUN, AT, TAKE, END = 0, 31, 32, -1
def read(g):
    m = {}; ins = []; res = []
    for l in open(g + '/meta.txt'):
        w = l.split()
        if w[0] == 'input': ins.append((int(w[2]), int(w[3])))
        elif w[0] == 'result': res.append((int(w[2]), int(w[3])))
        elif w[0] == 'kept': m['kept'] = l.strip()
        else: m[w[0]] = int(w[1])
    assert m['calls'] == 1, 'a list that needs several calls is not handled'
    sz = [n for a, n in ins]; at = [a for a, n in ins]; T = sz[0]
    if len(ins) == 6 and sz[:4] == [T] * 4 and sz[5] == 1: sets = [(at[0], WORD, T), (at[1], POS, T), (at[2], ROW, T), (at[3], ROW, T), (at[5], LAST, 1)]; mask = ins[4]
    elif len(ins) == 7 and sz[1] == 1 and sz[2] == 4 * T and sz[3:5] == [T, T] and sz[6] == 1: sets = [(at[0], WORD, T), (at[1], ZERO, 1)] + [(at[2] + 4 * T * s, POS, T) for s in range(3)] + [(at[2] + 12 * T, ZERO, T), (at[3], ROW, T), (at[4], ROW, T), (at[6], LAST, 1)]; mask = ins[5]
    else: sys.exit('inputs not known: %s' % sz)
    assert mask[1] % T == 0 and len(sets) <= 12
    blob = open(g + '/in.bin', 'rb').read(); blob += b'\0' * (-len(blob) % 8); use = []; k = 0
    while True:                                  # which weights every step uses (step record: 128 bytes from byte 64 on; a block's places = {chunk, byte, address, 0}, address with bits 31..30 = 2: weights, in units of 64 bytes)
        op, y, a, b = struct.unpack_from('<iIII', blob, 64 + 128 * k); n = struct.unpack_from('<5i', blob, 64 + 128 * k + 16)
        if op == END: break
        lo = None
        if op == RUN:
            for i in range(n[3]):
                ad = struct.unpack_from('<I', blob, n[2] + 16 * i + 8)[0]
                if ad >> 30 == 2: v = (ad & 0x3fffffff) << 6; lo = v if lo is None else min(lo, v)
        elif op == TAKE and b >> 30 == 1 and n[2]: lo = (b & 0x3fffffff) << 6
        use.append((op, lo)); k += 1
    return dict(g=g, m=m, T=T, sets=sets, mask=mask, logits=max(res, key=lambda r: r[1]), blob=blob, room=len(blob) + (-len(blob) % 4096), use=use)
Ls = [read(g) for g in gs]; total = os.path.getsize(p1)
if len(Ls) > 1: assert len({l['m'].get('kept') for l in Ls}) == 1 and len({l['m']['state_bytes'] for l in Ls}) == 1, 'the graphs do not share their caches: export them in one run with G6_GRAPH_ATTENTION=3'
cutb = [0]; top = 0                              # the weights' bytes where a new piece starts, from the first list
for i, (op, lo) in enumerate(Ls[0]['use']):
    if lo is None: continue
    if lo < top and len(cutb) > 1: sys.exit('step %d reaches back in the weights: export with G6_GRAPH_LAY=use' % i)
    top = max(top, lo)
    if lo - cutb[-1] > limit: cutb.append(lo)
def steps(l):                                    # the first step of every piece in this list
    f = [0]
    for c in cutb[1:]:
        j = next(i for i, (op, lo) in enumerate(l['use']) if lo is not None and lo >= c)
        while j > 0 and l['use'][j - 1][0] == AT: j -= 1      # never between moving a place and the step it belongs to
        f.append(j)
    return f
room = sum(l['room'] for l in Ls); state = 4096 + room + max(l['m']['memory_bytes'] for l in Ls); NP = len(cutb); code = open(p0, 'rb').read(); tag = struct.pack('<Q', 0x5157484943484c4d); assert code.count(tag) == 1
lines = ['lists %d' % len(Ls), 'pieces %d' % NP, 'state_bytes %d' % state, 'words %d' % Ls[0]['logits'][1]] + ['list %d words_per_call %d mask %d' % (k, l['T'], l['mask'][1] // l['T']) for k, l in enumerate(Ls)]
stop = int(os.environ.get('LM_STOP', '151645'))
for i in range(NP):
    last = i == NP - 1; wlo = cutb[i]; whi = total if last else cutb[i + 1]; head = 4096 + (room if i == 0 else 0)
    with open('%s/p1_%d.bin' % (out, i), 'wb') as f:
        at = 0
        for k, l in enumerate(Ls):
            fs = steps(l); first = fs[i]; count = 0 if last else fs[i + 1] - first
            h = struct.pack('<16Q', 0x334d4c3647 + k, 4096 + at, len(l['blob']) if i == 0 else 0, room, at, (head - wlo) & 0xffffffffffffffff, first, count, (1 if i == 0 else 0) | (2 if last else 0), l['mask'][0], l['mask'][1] // l['T'], l['logits'][0], l['logits'][1], stop, l['T'], len(l['sets'])) + b''.join(struct.pack('<IHH', a, kd, n) for a, kd, n in l['sets'])
            f.write(h + b'\0' * (1024 - len(h))); at += l['room']
        f.write(b'\0' * (4096 - 1024 * len(Ls)))
        if i == 0:
            for l in Ls: f.write(l['blob'] + b'\0' * (l['room'] - len(l['blob'])))
        with open(p1, 'rb') as s:
            s.seek(wlo); left = whi - wlo
            while left > 0: c = s.read(min(left, 1 << 24)); f.write(c); left -= len(c)
    for k, l in enumerate(Ls):
        d = '%s/l%dp%d' % (out, k, i); os.makedirs(d, exist_ok=True); open(d + '/p0.bin', 'wb').write(code.replace(tag, struct.pack('<Q', k))); shutil.copy(l['g'] + '/p2.bin', d + '/p2.bin')
        if os.path.lexists(d + '/p1.bin'): os.remove(d + '/p1.bin')
        os.symlink('../p1_%d.bin' % i, d + '/p1.bin')
        subprocess.check_call([sys.executable, '-I', here + '/desc_io.py', l['g'] + '/desc.bin', d + '/desc.bin', str(l['T']), str(l['logits'][1] if last else 1), 'state=%d' % (state // 4), 'position=%d' % l['T']], stdout=subprocess.DEVNULL)
    lines.append('piece %d weights %d bytes file %d bytes' % (i, whi - wlo, os.path.getsize('%s/p1_%d.bin' % (out, i))))
open(out + '/lm.txt', 'w').write('\n'.join(lines) + '\n'); print('\n'.join(lines))
