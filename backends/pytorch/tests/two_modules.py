# TEST ONLY: PyTorch keeps ONE compiled graph for all modules of the same shape and hands the weights over with every call. So each module must get its own weights, also after they were changed in place, and after a module is gone and another one took its place in memory.
import gc, os, sys, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'export'))
import torch, torch.nn as nn
from tensor_g6 import tensor_g6
torch.manual_seed(0); torch.set_grad_enabled(False)
def grid(w): q = w.abs().amax(1, keepdim=True) / 7; w.copy_(torch.round(w / q) * q)
class M(nn.Module):
    def __init__(s): super().__init__(); s.l = nn.Linear(256, 512, False); grid(s.l.weight)
    def forward(s, x): return torch.sigmoid(s.l(x)) + 1
new = lambda m: torch.compile(m, backend=tensor_g6, fullgraph=True, dynamic=False); x = torch.randn(16, 256); bad = 0
def check(name, f, m):
    global bad; w = m(x); e = float((f(x) - w).norm() / w.norm()); bad += not e < 2e-3; print('%-4s %-34s %.1e' % ('ok' if e < 2e-3 else 'OFF', name, e), flush=True)
a, b = M(), M(); f, g = new(a), new(b); check('first module', f, a); check('second module, same shape', g, b); check('first module again', f, a)
a.l.weight.mul_(-1); check('weights changed in place', f, a); check('second module again', g, b)
for i in range(4): c = M(); check('a new module after the old one, %d' % i, new(c), c); del c; gc.collect()
print('FAILED' if bad else 'PASS'); sys.exit(bool(bad))
