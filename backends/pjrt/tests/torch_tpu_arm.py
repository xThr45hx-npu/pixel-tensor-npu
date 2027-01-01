# TEST ONLY: ARM torch_tpu without FEX (torch_tpu.sh): two arrays, then a step that is not built, which has to stop with its name
import platform,time,torch,g6tpu
print('torch',torch.__version__,platform.machine(),flush=True)
a=torch.arange(1024,dtype=torch.float32).reshape(32,32)/64; b=(0.5-a.T).contiguous(); w=a+b; x,y=a.to('tpu'),b.to('tpu')
f=torch.compile(lambda p,q:p+q,backend='tpu'); t=time.time(); o=f(x,y).cpu(); e=(o-w).abs().max().item()
print('RESULT add on %s: largest error %.1e of values up to %.1f, %.1f s'%(x.device,e,w.abs().max(),time.time()-t),flush=True)
try: torch.compile(lambda p:torch.atan(p),backend='tpu')(x).cpu(); s=None
except Exception as err: s=str(err)
print('RESULT arc tangent:','NOT stopped' if s is None else 'stopped: '+' '.join(s.split())[:220],flush=True); raise SystemExit(0 if e==0 and s else 1)
