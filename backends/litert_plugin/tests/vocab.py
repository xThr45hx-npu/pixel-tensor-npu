# TEST ONLY: vocab.py MODEL.gguf ID ID ...  -> the words for these numbers (reads the token list of a GGUF file)
import sys, struct
f = open(sys.argv[1], 'rb'); rd = lambda fmt: struct.unpack('<' + fmt, f.read(struct.calcsize('<' + fmt)))
assert f.read(4) == b'GGUF'; ver, nt, nk = rd('IQQ')
def s(): return f.read(rd('Q')[0])
S = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}
def val(t):
    if t == 8: return s()
    if t == 9:
        et, n = rd('IQ'); return [val(et) for _ in range(n)]
    return rd(S[t])[0]
toks = None
for _ in range(nk):
    k = s(); v = val(rd('I')[0])
    if k == b'tokenizer.ggml.tokens': toks = v; break
print(b''.join(toks[int(i)] for i in sys.argv[2:]).decode('utf-8', 'replace').replace('Ġ', ' ').replace('Ċ', '\n'))
