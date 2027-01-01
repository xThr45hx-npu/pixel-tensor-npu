# TEST ONLY: the same models as in torch_tpu_layer.py through torch_xla (lazy: steps are collected until somebody looks, then compiled and run): two linear layers with SiLU and a norm between, then a whole transformer layer (width 2,048, 32 / 8 heads, rotary positions, SwiGLU). Ordinary random weights, PyTorch's own result in float64 is the key.
import os, sys, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'export'))
import torch, torch_xla, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(2); D, H, K, I, N = 2048, 32, 8, 6144, 16; Z = D // H
class Norm(nn.Module):
    def __init__(s, d): super().__init__(); s.w = nn.Parameter(1 + torch.randn(d) * .1)
    def forward(s, x): return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * s.w
def half(x): return torch.cat((-x[..., Z // 2:], x[..., :Z // 2]), -1)
class Small(nn.Module):
    def __init__(s): super().__init__(); s.a, s.n, s.b = nn.Linear(256, 512), Norm(512), nn.Linear(512, 256, False)
    def forward(s, x): return s.b(F.silu(s.n(s.a(x))))
class Layer(nn.Module):
    def __init__(s):
        super().__init__(); L = lambda a, b: nn.Linear(a, b, False); s.n1, s.n2 = Norm(D), Norm(D); s.q, s.k, s.v, s.o = L(D, D), L(D, K * Z), L(D, K * Z), L(D, D); s.g, s.u, s.d = L(D, I), L(D, I), L(I, D)
        t = torch.outer(torch.arange(N).float(), 1e4 ** (-torch.arange(0, Z, 2).float() / Z)); t = torch.cat((t, t), -1); s.register_buffer('c', t.cos()); s.register_buffer('s', t.sin())
    def forward(s, x):
        h = s.n1(x); f = lambda y, n: y.view(1, N, n, Z).transpose(1, 2); q, k, v = f(s.q(h), H), f(s.k(h), K), f(s.v(h), K); q = q * s.c + half(q) * s.s; k = k * s.c + half(k) * s.s
        r = lambda y: y[:, :, None].expand(1, K, H // K, N, Z).reshape(1, H, N, Z); a = torch.softmax(q @ r(k).transpose(2, 3) * Z ** -.5, -1) @ r(v); x = x + s.o(a.transpose(1, 2).reshape(1, N, D)); h = s.n2(x); return x + s.d(F.silu(s.g(h)) * s.u(h))
bad = 0; d = torch_xla.device(); print('torch', torch.__version__, 'torch_xla', torch_xla.__version__, 'device', d, flush=True)
a = torch.randn(32, 32); e = float(((a.to(d) + 1.5).cpu() - (a + 1.5)).abs().max()); bad += e != 0; print('%-4s addition: largest error %.1e' % ('OFF' if e else 'ok', e), flush=True)
for name, m, x in (('small', Small(), torch.randn(16, 256)), ('layer', Layer(), torch.randn(1, N, D))):
    try:
        with torch.no_grad(): w = m.double()(x.double()); t = m.float().to(d); y = t(x.to(d)).cpu(); y2 = t(x.to(d)).cpu(); z = t((x * 1.5 + 1).to(d)).cpu(); r = lambda q: float((q - w).norm() / w.norm())
        ok = r(y) < 2e-2 < r(z) and torch.equal(y, y2); bad += not ok; print('%-4s %s: difference to float64 %.2e, same bytes twice: %s, control with another input %.1e' % ('ok' if ok else 'OFF', name, r(y), torch.equal(y, y2), r(z)), flush=True)
    except Exception as x_: bad += 1; print('OFF ', name, 'stopped:', str(x_).strip().split('\n')[0][:400], flush=True)
print('FAILED' if bad else 'PASS'); sys.exit(bool(bad))
