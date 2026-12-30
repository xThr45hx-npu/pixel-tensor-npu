# TEST ONLY: torch.compile(backend="tpu") with torch_tpu, two arrays
import time,torch; t0=time.time(); print('torch',torch.__version__,'devices',torch.accelerator.device_count(),torch.accelerator.current_accelerator(),'%.1f s'%(time.time()-t0),flush=True)
a=torch.arange(1024,dtype=torch.float32).reshape(32,32)/64; b=0.5-a.T; w=a+b
x,y=a.to('tpu'),b.contiguous().to('tpu'); print('on device',x.device,flush=True)
f=torch.compile(lambda p,q:p+q,backend='tpu'); t=time.time(); o=f(x,y).cpu()
print('RESULT torch.compile(backend="tpu") add: largest error %.1e of values up to %.1f, %.1f s'%((o-w).abs().max(),w.abs().max(),time.time()-t),flush=True); print('first values',o[0,:4].tolist(),'expected',w[0,:4].tolist(),flush=True)
