# TEST TOOL: makes a language-model program for the LM loop (kernels/jit/jit_p0.c, G6_LM) out of what G6_GRAPH_EXPORT wrote for the one-word graph.
# usage: lm_pack.py EXPORT/gN EXPORT/p1.bin P0_LM.bin OUT_DIR      -> OUT_DIR/{desc.bin,p0.bin,p2.bin} (inputs: word [1,1], state, position [1,1]; output: logits), OUT_DIR/p1.bin (header + list of steps + packed weights), OUT_DIR/lm.txt
import sys, os, struct, shutil, subprocess
g, p1, p0, out = sys.argv[1:5]; os.makedirs(out, exist_ok=True); here = os.path.dirname(os.path.abspath(__file__))
m = {}; ins = []; res = []
for l in open(g + '/meta.txt'):
    w = l.split()
    if w[0] == 'input': ins.append((int(w[2]), int(w[3])))
    elif w[0] == 'result': res.append((int(w[2]), int(w[3])))
    else: m[w[0]] = int(w[1])
assert m['calls'] == 1, 'a list that needs several calls is not handled yet'
assert [n for a, n in ins] == [1, 1, 1, 1, ins[4][1], 1], ins            # word, position, key row, value row, mask, result row
logits = max(res, key=lambda r: r[1]); blob = open(g + '/in.bin', 'rb').read(); blob += b'\0' * (-len(blob) % 8); pad = -len(blob) % 4096; weights = 4096 + len(blob) + pad
MAGIC = 0x314d4c3647          # "G6LM1"
STOP = int(os.environ.get('LM_STOP', '151645'))      # the word that ends an answer (<|im_end|> of Qwen3); the program gives it when asked for a position past its context
h = struct.pack('<14Q', MAGIC, 4096, len(blob), weights, *[a for a, n in ins], ins[4][1], logits[0], logits[1], STOP)
with open(out + '/p1.bin', 'wb') as f:
    f.write(h + b'\0' * (4096 - len(h)) + blob + b'\0' * pad)
    with open(p1, 'rb') as s: shutil.copyfileobj(s, f, 1 << 24)
state = 4096 + len(blob) + pad + m['memory_bytes']
shutil.copy(p0, out + '/p0.bin'); shutil.copy(g + '/p2.bin', out + '/p2.bin')
# desc_io.py gives the description its three inputs and their sizes. It is not in this repository yet
if not os.path.exists(here + '/desc_io.py'): sys.exit('desc_io.py is missing: the step that edits the program description is not published yet')
subprocess.check_call([sys.executable, '-I', here + '/desc_io.py', g + '/desc.bin', out + '/desc.bin', '1', str(logits[1]), 'state=%d' % (state // 4), 'position=1'], stdout=subprocess.DEVNULL)
open(out + '/lm.txt', 'w').write('state_bytes %d\nwords %d\nmask %d\nweights_bytes %d\n' % (state, logits[1], ins[4][1], os.path.getsize(out + '/p1.bin')))
print(open(out + '/lm.txt').read())
