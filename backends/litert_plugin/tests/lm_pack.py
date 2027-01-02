# TEST TOOL: makes the program(s) of a language model for the LM loop (kernels/jit/jit_p0.c, G6_LM) out of what G6_GRAPH_EXPORT wrote for the one-word graph.
# usage: lm_pack.py EXPORT/gN EXPORT/p1.bin P0_LM.bin OUT_DIR [LIMIT_BYTES]
#   -> OUT_DIR/p0/{desc.bin,p0.bin,p2.bin,p1.bin}, OUT_DIR/p1/.., ..: one program per piece of the weights (a piece holds at most LIMIT_BYTES, default 1.9e9: one program file cannot carry more than 2 GB), OUT_DIR/lm.txt
# More than one piece needs the weights in the order of their use: export with G6_GRAPH_LAY=use.
# Inputs of the one-word graph, as llama.cpp gives them: the usual six (word, position, key row, value row, mask, result row), or seven for models that count positions in four parts
# (word, state cell, 4 positions [p, p, p, 0], key row, value row, mask, result row).
import sys, os, struct, shutil, subprocess
g, p1, p0, out = sys.argv[1:5]; limit = float(sys.argv[5]) if len(sys.argv) > 5 else 1.9e9; os.makedirs(out, exist_ok=True); here = os.path.dirname(os.path.abspath(__file__))
m = {}; ins = []; res = []
for l in open(g + '/meta.txt'):
    w = l.split()
    if w[0] == 'input': ins.append((int(w[2]), int(w[3])))
    elif w[0] == 'result': res.append((int(w[2]), int(w[3])))
    else: m[w[0]] = int(w[1])
assert m['calls'] == 1, 'a list that needs several calls is not handled'
WORD, POS, ZERO = 0, 1, 2; sizes = [n for a, n in ins]; at = [a for a, n in ins]
if len(ins) == 6 and sizes[:4] == [1, 1, 1, 1] and sizes[5] == 1: sets = [(at[0], WORD), (at[1], POS), (at[2], POS), (at[3], POS), (at[5], ZERO)]; mask = ins[4]
elif len(ins) == 7 and sizes[:2] == [1, 1] and sizes[2] == 4 and sizes[3:5] == [1, 1] and sizes[6] == 1: sets = [(at[0], WORD), (at[1], ZERO), (at[2], POS), (at[2] + 4, POS), (at[2] + 8, POS), (at[2] + 12, ZERO), (at[3], POS), (at[4], POS), (at[6], ZERO)]; mask = ins[5]
else: sys.exit('inputs not known: %s' % sizes)
logits = max(res, key=lambda r: r[1]); blob = open(g + '/in.bin', 'rb').read(); blob += b'\0' * (-len(blob) % 8); room = len(blob) + (-len(blob) % 4096)
# which weights every step uses (step record: 128 bytes from byte 64 on; a block's places = {chunk, byte, address, 0}, address with bits 31..30 = 2: weights, in units of 64 bytes)
RUN, AT, TAKE, END = 0, 31, 32, -1; use = []; k = 0
while True:
    op, y, a, b = struct.unpack_from('<iIII', blob, 64 + 128 * k); n = struct.unpack_from('<5i', blob, 64 + 128 * k + 16)
    if op == END: break
    lo = None
    if op == RUN:
        for i in range(n[3]):
            ad = struct.unpack_from('<I', blob, n[2] + 16 * i + 8)[0]
            if ad >> 30 == 2: v = (ad & 0x3fffffff) << 6; lo = v if lo is None else min(lo, v)
    elif op == TAKE and b >> 30 == 1 and n[2]: lo = (b & 0x3fffffff) << 6
    use.append((op, lo)); k += 1
total = os.path.getsize(p1); cuts = [(0, 0)]; top = 0          # (first step, first weight byte) of every piece
for i, (op, lo) in enumerate(use):
    if lo is None: continue
    if lo < top and len(cuts) > 1: sys.exit('step %d reaches back in the weights: export with G6_GRAPH_LAY=use' % i)
    top = max(top, lo)
    if lo - cuts[-1][1] > limit:
        j = i
        while j > 0 and use[j - 1][0] == AT: j -= 1      # never between moving a place and the step it belongs to
        cuts.append((j, lo))
if len(cuts) > 1 and any(lo is not None and lo < t for (op, lo), t in zip(use, [0] * 0)): pass
MAGIC = 0x324d4c3647          # "G6LM2"
state = 4096 + room + m['memory_bytes']; lines = ['programs %d' % len(cuts), 'state_bytes %d' % state, 'words %d' % logits[1], 'mask %d' % mask[1]]
for i, (first, wlo) in enumerate(cuts):
    d = '%s/p%d' % (out, i); os.makedirs(d, exist_ok=True); last = i == len(cuts) - 1; whi = total if last else cuts[i + 1][1]; count = 0 if last else cuts[i + 1][0] - first
    head = 4096 + (room if i == 0 else 0); flags = (1 if i == 0 else 0) | (2 if last else 0)
    h = struct.pack('<14Q', MAGIC, 4096, len(blob) if i == 0 else 0, room, (head - wlo) & 0xffffffffffffffff, first, count, flags, mask[0], mask[1], logits[0], logits[1], int(os.environ.get('LM_STOP', '151645')), len(sets)) + b''.join(struct.pack('<II', a, kd) for a, kd in sets)
    with open(d + '/p1.bin', 'wb') as f:
        f.write(h + b'\0' * (4096 - len(h)))
        if i == 0: f.write(blob + b'\0' * (room - len(blob)))
        with open(p1, 'rb') as s:
            s.seek(wlo); left = whi - wlo
            while left > 0: c = s.read(min(left, 1 << 24)); f.write(c); left -= len(c)
    shutil.copy(p0, d + '/p0.bin'); shutil.copy(g + '/p2.bin', d + '/p2.bin')
    subprocess.check_call([sys.executable, '-I', here + '/desc_io.py', g + '/desc.bin', d + '/desc.bin', '1', str(logits[1] if last else 1), 'state=%d' % (state // 4), 'position=1'], stdout=subprocess.DEVNULL)
    lines.append('program %d steps %d..%s weights %d bytes file %d bytes' % (i, first, 'end' if last else str(cuts[i + 1][0]), whi - wlo, os.path.getsize(d + '/p1.bin')))
open(out + '/lm.txt', 'w').write('\n'.join(lines) + '\n'); print('\n'.join(lines))
