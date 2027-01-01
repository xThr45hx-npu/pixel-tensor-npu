# TEST ONLY: PyTorch's own way of using it. The layer has the 4-bit weights of the NPU tiles, so PyTorch on the CPU is the answer key.
import os, sys, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'export'))
import torch, torch.nn as nn, torch.nn.functional as F
from tensor_g6 import tensor_g6
torch.manual_seed(1)
class Mlp(nn.Module):
    def __init__(s, d=300, h=700): super().__init__(); s.a = nn.Linear(d, h, False); s.b = nn.Linear(d, h, False); s.c = nn.Linear(h, d); s.w = nn.Parameter(torch.ones(d) * 1.1)
    def forward(s, x): y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * s.w; return x + s.c(F.silu(s.a(y)) * s.b(y))
m = Mlp().eval()
with torch.no_grad():
    for l in (m.a, m.b, m.c): q = l.weight.abs().amax(1, keepdim=True) / 7; l.weight.copy_(torch.round(l.weight / q) * q)
c = torch.compile(m, backend=tensor_g6, fullgraph=True); bad = 0
with torch.no_grad():
    for i in range(3): x = torch.randn(2, 11, 300) * (i + 1); y, w = c(x), m(x); e = float((y - w).norm() / w.norm()); ok = e < 1e-3 and y.shape == w.shape; bad += not ok; print('input %d: shape %s, relative difference to PyTorch %.1e %s' % (i, tuple(y.shape), e, 'ok' if ok else 'OFF'), flush=True)
    try: torch.compile(lambda x: torch.atan(x) + 1, backend=tensor_g6)(torch.randn(4, 4)); print('unknown step: NO ERROR'); bad += 1
    except Exception as e: t = str(e).split('\n'); t = next((l for l in t if 'atan' in l), t[0]); ok = 'atan' in t; bad += not ok; print('unknown step gives an error with its name:', t[:140], 'ok' if ok else 'OFF')
print('FAILED' if bad else 'PASS'); sys.exit(bad)
