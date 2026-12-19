#!/usr/bin/env python3
# hf2spm.py — turn the Hugging Face tokenizer a .litertlm bundles (zlib tokenizer.json) into the SentencePiece
# .model protobuf common/spm_bpe.c reads. Gemma's HF BPE was converted from SentencePiece: merges are in score order,
# so a piece's score is minus the rank of the first merge that makes it.
#
# usage: hf2spm.py MODEL.litertlm OUT.spm      (or: hf2spm.py tokenizer.json OUT.spm)
import json, struct, sys, zlib

def varint(v):
    out = bytearray()
    while True:
        b = v & 0x7f; v >>= 7
        out.append(b | (0x80 if v else 0))
        if not v: return bytes(out)

def field(n, wire, payload):
    key = varint(n << 3 | wire)
    if wire == 2: return key + varint(len(payload)) + payload
    return key + payload

def load(path):
    d = open(path, 'rb').read()
    if not d.startswith(b'LITERTLM'): return json.loads(d)
    # the zlib section: an 8-byte size, then a zlib stream (78 9c / 78 da / 78 01)
    for i in range(0, len(d) - 10, 0x4000):
        n = struct.unpack_from('<Q', d, i)[0]
        if d[i + 8] == 0x78 and d[i + 9] in (0x01, 0x9c, 0xda) and 1000 < n < 1 << 31:
            try:
                t = zlib.decompressobj().decompress(d[i + 8:], n)
                if b'"model"' in t[:4096] or len(t) == n: return json.loads(t)
            except zlib.error: pass
    sys.exit('no tokenizer section')

j = load(sys.argv[1]); m = j['model']
assert m['type'] == 'BPE', m['type']
vocab = m['vocab']; inv = [None] * len(vocab)
for s, i in vocab.items(): inv[i] = s
rank = {}
for r, mg in enumerate(m['merges']):
    a, b = mg.split(' ', 1) if isinstance(mg, str) else mg
    rank.setdefault(a + b, r)
special = {t['id']: t for t in j['added_tokens']}
ids = {t['content']: t['id'] for t in j['added_tokens']}
out = bytearray()
for i, s in enumerate(inv):
    if i in special:
        ty = 2 if s == m.get('unk_token') else (3 if s in ('<pad>', '<eos>', '<bos>') else 4)
    elif len(s) == 6 and s.startswith('<0x') and s.endswith('>'): ty = 6
    else: ty = 1
    score = -float(rank[s]) if s in rank else (0.0 if ty == 1 and len(s) == 1 else -1e9)
    p = field(1, 2, s.encode()) + field(2, 5, struct.pack('<f', score)) + field(3, 0, varint(ty))
    out += field(1, 2, p)
trainer = (field(3, 0, varint(2)) + field(35, 0, varint(1 if m.get('byte_fallback') else 0)) +
           field(40, 0, varint(ids.get(m.get('unk_token'), 0))) + field(41, 0, varint(ids['<bos>'])) +
           field(42, 0, varint(ids['<eos>'])))
normalizer = field(1, 2, b'identity') + field(3, 0, varint(0)) + field(5, 0, varint(1))
out += field(2, 2, trainer) + field(3, 2, normalizer)
open(sys.argv[2], 'wb').write(out)
print(f'{len(inv)} pieces, {len(rank)} merged, bos {ids["<bos>"]} eos {ids["<eos>"]}')
