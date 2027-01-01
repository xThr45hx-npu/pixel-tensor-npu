# read.py: the program as a PJRT plug-in gets it (StableHLO bytecode) -> plain text without notes for several chips, read with JAX's own reader. Started by the worker, one folder per line.
import sys,os,re; os.environ['JAX_PLATFORMS']='cpu'
from jax._src.interpreters import mlir as M
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import stablehlo
LOW={'maximum':('-3.40282347E+38','0xFF800000'),'minimum':('3.40282347E+38','0x7F800000')}
def limits(t):   # torch_tpu starts max / min from the lowest / highest float, the steps after this one expect -inf / +inf. Same result unless a whole row is -inf / +inf.
    for k,(a,b) in LOW.items():
        for v in set(re.findall(r'init: (%\w+)\) applies stablehlo\.'+k,t)):
            d=re.search(r'^( *)'+re.escape(v)+r' = stablehlo\.constant dense<'+re.escape(a)+r'> : tensor<f32>$',t,re.M)
            if d: t=t[:d.end()]+'\n%s%s_g6 = stablehlo.constant dense<%s> : tensor<f32>'%(d.group(1),v,b)+t[d.end():]; t=t.replace('init: %s) applies stablehlo.%s'%(v,k),'init: %s_g6) applies stablehlo.%s'%(v,k))
    return t
def order(t):    # broadcast_in_dim with dims out of order also swaps dimensions. Write the swap as its own step.
    n=[0]
    def f(m):
        sp,r,v,ds,sh,el,rest=m.groups(); d=[int(i) for i in ds.split(',')]
        if d==sorted(d): return m.group(0)
        q=sorted(range(len(d)),key=lambda i:d[i]); a=sh.rstrip('x').split('x'); ty='x'.join([a[i] for i in q]+[el]); n[0]+=1; w='%%g6t%d'%n[0]
        return '%s%s = stablehlo.transpose %s, dims = [%s] : (tensor<%s%s>) -> tensor<%s>\n%s%s = stablehlo.broadcast_in_dim %s, dims = [%s] : (tensor<%s>) -> %s'%(sp,w,v,', '.join(map(str,q)),sh,el,ty,sp,r,w,', '.join(map(str,sorted(d))),ty,rest)
    return re.sub(r'^( *)(%\w+) = stablehlo\.broadcast_in_dim (%\w+), dims = \[([\d, ]+)\] : \(tensor<((?:\d+x)+)(\w+)>\) -> (.*)$',f,t,flags=re.M)
def one(d):
    d_=d
    b=open(d+'/prog.mlirbc','rb').read(); c=M.make_ir_context()
    with c:
        try: m=stablehlo.deserialize_portable_artifact(c,b)
        except Exception: m=ir.Module.parse(b)          # torch_tpu may send plain StableHLO
        drop=[]
        def walk(o):
            for k in [a if isinstance(a,str) else a.name for a in o.attributes]:
                if k.startswith(('sdy.','mhlo.','jax.','xla.')): del o.attributes[k]
            for r in o.regions:
                for bl in r:
                    for q in bl: drop.append(q.operation) if q.operation.name.startswith('sdy.') else walk(q.operation)
        walk(m.operation)
        for o in drop:                                    # one chip: a sharding step passes its value on, a mesh is only a name
            for i,r in enumerate(o.results): r.replace_all_uses_with(o.operands[i])
            o.erase()
        don=[]; f=[f for f in m.body.operations if f.operation.name=='func.func' and str(f.attributes['sym_name']).strip('"')=='main']
        if f and 'arg_attrs' in f[0].attributes: don=[i for i,d in enumerate(f[0].attributes['arg_attrs']) if re.search(r'tf\.aliasing_output|jax\.buffer_donor',str(d))]
        open(d_+'/donate','w').write(' '.join(map(str,don)))   # inputs that JAX gives away
        for f in m.body.operations:
            for a in ('arg_attrs','res_attrs'):
                if a in f.attributes: del f.attributes[a]
        open(d+'/prog.txt','w').write(order(limits(m.operation.get_asm(enable_debug_info=False))))
for l in sys.stdin:
    d=l.strip()
    try: one(d)
    except BaseException as e: open(d+'/err','w').write('%s: %s'%(type(e).__name__,str(e).replace('\n',' ')[:1400]))
    print('G6 fail '+open(d+'/err').read() if os.path.exists(d+'/err') else 'G6 ok',flush=True)
