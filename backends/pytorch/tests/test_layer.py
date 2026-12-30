# TEST ONLY: a whole transformer layer (norm, attention with rotary positions, SwiGLU; width 2,048, 32 / 8 heads, 16 words) through torch.compile. The weights lie on the NPU's 4-bit grid, so PyTorch on the CPU is the answer key.
import os, sys, time, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'export'))
import torch, torch.nn as nn, torch.nn.functional as F
from tensor_g6 import tensor_g6
torch.manual_seed(2); D, H, K, I, N = 2048, 32, 8, 6144, 16; Z = D // H
class Norm(nn.Module):
    def __init__(s): super().__init__(); s.w = nn.Parameter(1 + torch.randn(D) * .1)
    def forward(s, x): return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * s.w
def half(x): return torch.cat((-x[..., Z // 2:], x[..., :Z // 2]), -1)
class Layer(nn.Module):
    def __init__(s):
        super().__init__(); L = lambda a, b: nn.Linear(a, b, False); s.n1, s.n2 = Norm(), Norm(); s.q, s.k, s.v, s.o = L(D, D), L(D, K * Z), L(D, K * Z), L(D, D); s.g, s.u, s.d = L(D, I), L(D, I), L(I, D)
        t = torch.outer(torch.arange(N).float(), 1e4 ** (-torch.arange(0, Z, 2).float() / Z)); t = torch.cat((t, t), -1); s.register_buffer('c', t.cos()); s.register_buffer('s', t.sin())
    def forward(s, x):
        h = s.n1(x); f = lambda y, n: y.view(1, N, n, Z).transpose(1, 2); q, k, v = f(s.q(h), H), f(s.k(h), K), f(s.v(h), K); q = q * s.c + half(q) * s.s; k = k * s.c + half(k) * s.s
        r = lambda y: y[:, :, None].expand(1, K, H // K, N, Z).reshape(1, H, N, Z); a = torch.softmax(q @ r(k).transpose(2, 3) * Z ** -.5, -1) @ r(v); x = x + s.o(a.transpose(1, 2).reshape(1, N, D)); h = s.n2(x); return x + s.d(F.silu(s.g(h)) * s.u(h))
m = Layer().eval()
with torch.no_grad():
    for l in m.modules():
        if isinstance(l, nn.Linear): q = l.weight.abs().amax(1, keepdim=True) / 7; l.weight.copy_(torch.round(l.weight / q) * q)
    c = torch.compile(m, backend=tensor_g6, fullgraph=True); bad = 0
    for i in range(3): x = torch.randn(1, N, D); y, w = c(x), m(x); e = float((y - w).norm() / w.norm()); ok = e < 2e-3; bad += not ok; print('input %d: relative difference to PyTorch %.1e %s' % (i, e, 'ok' if ok else 'OFF'), flush=True)
    e = float((c(x * 1.5 + 1) - w).norm() / w.norm()); bad += e < 1e-2; print('control, another input: %.1e %s' % (e, 'ok' if e > 1e-2 else 'OFF'))
print('FAILED' if bad else 'PASS'); sys.exit(bool(bad))
