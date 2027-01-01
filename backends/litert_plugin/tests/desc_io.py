# TEST TOOL: sets the sizes of a program description's input 0 and output and adds more f32 inputs. Flatbuffers only point forward, so the port list, its tables and both input lists are written again at the end.
# usage: desc_io.py IN_desc.bin OUT_desc.bin IN0_VALUES OUT_VALUES [NAME=VALUES ...]      every tensor is f32 [1, VALUES]; the added inputs come after input 0, in this order
# What Google's checker wants (found by trying, INT1_LOG.md step 10): tables keep their place within 8 bytes; a new input stands in the graph's input list AND in the input list of its function "main".
import sys, struct
b = bytearray(open(sys.argv[1], 'rb').read()); in0, out0 = int(sys.argv[3]), int(sys.argv[4]); more = [(a.split('=')[0].encode(), int(a.split('=')[1])) for a in sys.argv[5:]]
u32 = lambda B, o: struct.unpack_from('<I', B, o)[0]; i32 = lambda B, o: struct.unpack_from('<i', B, o)[0]; u16 = lambda B, o: struct.unpack_from('<H', B, o)[0]
def fields(B, t): vt = t - i32(B, t); return vt, [u16(B, vt + 4 + 2 * i) for i in range((u16(B, vt) - 4) // 2)], u16(B, vt + 2)
root = u32(b, 0); _, f, _ = fields(b, root); fo = root + f[0]; v = fo + u32(b, fo); n = u32(b, v); assert v + 4 + n == len(b), 'the inner buffer is not the last thing in the file'
w = bytearray(b[v + 4:]); assert w[4:8] == b'DWS0'
wr = u32(w, 0); _, wf, _ = fields(w, wr); go = wr + wf[3]; gv = go + u32(w, go); g = gv + 4 + u32(w, gv + 4); _, gf, _ = fields(w, g)
def tables(po): pv = po + u32(w, po); return [pv + 4 + 4 * i + u32(w, pv + 4 + 4 * i) for i in range(u32(w, pv))]
def pad(a):
    while len(w) % a: w.append(0)
def point(slot, target): struct.pack_into('<I', w, slot, target - slot)
def new_vec(po, count): pad(4); at = len(w); w.extend(struct.pack('<I', count)); w.extend(b'\0' * 4 * count); point(po, at); return [at + 4 + 4 * i for i in range(count)]
def copy_port(t, name=None, shape=None):
    vt, pf, size = fields(w, t); pad(4)
    while len(w) % 8 != t % 8: w.extend(b'\0' * 4)
    at = len(w); w.extend(w[t:t + size]); struct.pack_into('<i', w, at, at - vt)
    sa = t + pf[0]; sv = sa + u32(w, sa); shape = [i32(w, sv + 4 + 4 * i) for i in range(u32(w, sv))] if shape is None else shape
    na = t + pf[2]; nv = na + u32(w, na); name = bytes(w[nv + 4:nv + 4 + u32(w, nv)]) if name is None else name
    pad(4); s_at = len(w); w.extend(struct.pack('<I', len(shape))); w.extend(struct.pack('<%di' % len(shape), *shape)); point(at + pf[0], s_at)
    pad(4); n_at = len(w); w.extend(struct.pack('<I', len(name))); w.extend(name + b'\0'); point(at + pf[2], n_at); return at
def port_of(t): _, tf, _ = fields(w, t); return u32(w, t + tf[0]) if tf and tf[0] else 0
ports = tables(g + gf[0]); ins = [port_of(t) for t in tables(g + gf[1])]; outs_t = tables(g + gf[2]); outs = [port_of(t) for t in outs_t]; assert len(ins) == 1 and len(outs) == 1
ref = outs_t[0]; rvt, _, rsize = fields(w, ref)              # a table with one field, the port's number: the pattern for list entries
slots = new_vec(g + gf[0], len(ports) + len(more))
for i, (s, t) in enumerate(zip(slots, ports)): point(s, copy_port(t, None, [1, in0] if i == ins[0] else [1, out0] if i == outs[0] else None))
for s, (name, values) in zip(slots[len(ports):], more): point(s, copy_port(ports[ins[0]], name, [1, values]))
def entries(po, numbers):
    for s, pi in zip(new_vec(po, len(numbers)), numbers): pad(4); at = len(w); w.extend(w[ref:ref + rsize]); struct.pack_into('<i', w, at, at - rvt); struct.pack_into('<I', w, at + 4, pi); point(s, at)
added = list(range(len(ports), len(ports) + len(more))); entries(g + gf[1], ins + added)
fn = tables(g + gf[3])[0]; _, ff, _ = fields(w, fn); entries(fn + ff[3], [port_of(t) for t in tables(fn + ff[3])] + added)
pad(8); struct.pack_into('<I', b, v, len(w)); out = bytes(b[:v + 4]) + bytes(w); open(sys.argv[2], 'wb').write(out); print('wrote', sys.argv[2], len(out), 'bytes; inputs are ports', ins + added, 'output port', outs)
