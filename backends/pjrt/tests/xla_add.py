# TEST ONLY: torch_xla, two arrays
import os,time,torch,torch_xla
print('torch',torch.__version__,'torch_xla',torch_xla.__version__,'PJRT_DEVICE',os.environ.get('PJRT_DEVICE'),flush=True); d=torch_xla.device(); print('device',d,flush=True)
a=torch.arange(1024,dtype=torch.float32).reshape(32,32)/64; b=(0.5-a.T).contiguous(); w=a+b; t=time.time(); o=(a.to(d)+b.to(d)).cpu(); print('RESULT torch_xla add: largest error %.1e of values up to %.1f, %.1f s'%((o-w).abs().max(),w.abs().max(),time.time()-t),flush=True)
