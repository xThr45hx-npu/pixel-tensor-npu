# TEST ONLY: whole transformer layers the way JAX people write them, jax.jit(layer)(weights, x), against an answer key in float64 (numpy, made once, kept in the file given as KEY).
# llama: RMS norm, rotary positions, 32 / 8 heads, SwiGLU, width 2,048. gpt: LayerNorm, einsum, mask with where, GELU. The weights are ordinary random numbers, not made for the NPU. Control: other weights must give another answer.
import os, sys, time, numpy as np
D,H,K,I,N=2048,32,8,6144,16; Z=D//H; r=np.random.default_rng(5); f=np.float32; W=lambda a,b:(r.standard_normal((a,b))*a**-.5).astype(f)
P=dict(n1=(1+.1*r.standard_normal(D)).astype(f),n2=(1+.1*r.standard_normal(D)).astype(f),q=W(D,D),k=W(D,K*Z),v=W(D,K*Z),o=W(D,D),g=W(D,I),u=W(D,I),d=W(I,D)); X=r.standard_normal((1,N,D)).astype(f)
t=np.outer(np.arange(N),1e4**(-np.arange(0,Z,2)/Z)); t=np.concatenate((t,t),-1)
def key(p,x,kind):                                    # plain numpy, float64
    p={a:b.astype(np.float64) for a,b in p.items()}; x=x.astype(np.float64)[0]; c,s=np.cos(t.astype(f)).astype(np.float64),np.sin(t.astype(f)).astype(np.float64); M=lambda a,b:np.einsum('ik,kj->ij',a,b)
    norm=(lambda y,w:y/np.sqrt((y*y).mean(-1,keepdims=True)+1e-5)*w) if kind=='llama' else (lambda y,w:(y-y.mean(-1,keepdims=True))/np.sqrt(y.var(-1,keepdims=True)+1e-5)*w)
    h=norm(x,p['n1']); q,k,v=[M(h,p[a]).reshape(N,-1,Z).transpose(1,0,2) for a in 'qkv']
    if kind=='llama': R=lambda y:y*c+np.concatenate((-y[...,Z//2:],y[...,:Z//2]),-1)*s; q,k=R(q),R(k)
    k,v=[np.repeat(y,H//K,0) for y in (k,v)]; a=np.einsum('hik,hjk->hij',q,k)*Z**-.5+np.triu(np.full((N,N),-1e9),1); a=np.exp(a-a.max(-1,keepdims=True)); a/=a.sum(-1,keepdims=True); x=x+M(np.einsum('hij,hjk->hik',a,v).transpose(1,0,2).reshape(N,D),p['o']); h=norm(x,p['n2']); g=M(h,p['g'])
    return (x+M(g/(1+np.exp(-g))*M(h,p['u']) if kind=='llama' else g*.5*(1+np.tanh(np.sqrt(2/np.pi)*(g+.044715*g**3))),p['d']))[None]
F=os.environ.get('KEY','jax_layer_key.npz')
if not os.path.exists(F): np.savez(F,**{k:key(P,X,k) for k in ('llama','gpt')})
A=np.load(F)
import jax, jax.numpy as jnp
c,s=np.cos(t.astype(f)),np.sin(t.astype(f)); half=lambda x:jnp.concatenate((-x[...,Z//2:],x[...,:Z//2]),-1)
def llama(p,x):
    norm=lambda y,w:y*jax.lax.rsqrt(jnp.mean(y*y,-1,keepdims=True)+1e-5)*w; h=norm(x,p['n1']); y=lambda w,n:(h@w).reshape(1,N,n,Z).transpose(0,2,1,3); q,k,v=y(p['q'],H),y(p['k'],K),y(p['v'],K); q=q*c+half(q)*s; k=k*c+half(k)*s; R=lambda y:jnp.repeat(y,H//K,1)
    a=jax.nn.softmax(q@R(k).swapaxes(2,3)*Z**-.5+jnp.triu(jnp.full((N,N),-1e9,f),1),-1)@R(v); x=x+a.transpose(0,2,1,3).reshape(1,N,D)@p['o']; h=norm(x,p['n2']); return x+(jax.nn.silu(h@p['g'])*(h@p['u']))@p['d']
def gpt(p,x):
    norm=lambda y,w:(y-y.mean(-1,keepdims=True))/jnp.sqrt(y.var(-1,keepdims=True)+1e-5)*w; h=norm(x,p['n1']); q,k,v=[jnp.einsum('btd,dk->btk',h,p[a]).reshape(1,N,-1,Z) for a in 'qkv']; k,v=[jnp.repeat(y,H//K,2) for y in (k,v)]
    a=jnp.einsum('bqhd,bkhd->bhqk',q,k)/jnp.sqrt(Z); a=jax.nn.softmax(jnp.where(jnp.tril(jnp.ones((N,N),bool)),a,-1e9),-1); x=x+jnp.einsum('bhqk,bkhd->bqhd',a,v).reshape(1,N,D)@p['o']; h=norm(x,p['n2']); return x+jax.nn.gelu(h@p['g'])@p['d']
d=jax.devices()[0]; print('device',d,jax.__version__,flush=True); bad=0; e=lambda a,b:float(np.linalg.norm(a-b)/np.linalg.norm(b)); p=jax.device_put(P,d); x=jax.device_put(X,d); lim=float(os.environ.get('LIMIT','2e-2'))
for n,g in (('llama',llama),('gpt',gpt)):
    try:
        j=jax.jit(g); T=time.time(); o=np.asarray(j(p,x)); T=time.time()-T; m,b=e(o,A[n]),e(o-X,A[n]-X); same=all(np.asarray(j(p,x)).tobytes()==o.tobytes() for _ in range(5)); z=np.asarray(j({**p,'o':p['o']*2},x)); w=e(z,A[n]); ok=m<lim and same and w>lim; q=np.asarray(j(p,x)).tobytes()==o.tobytes(); ok&=q
        print('%-4s %-6s difference to float64: %.2e (without the residual: %.2e), same bytes 5 times: %s, other weights: %.1e, first weights again: %s, first call %.2f s'%('ok' if ok else 'OFF',n,m,b,same,w,'same bytes' if q else 'NOT THE SAME',T),flush=True); bad+=not ok
    except Exception as x_: print('OFF ',n,'stopped:',str(x_).split('\n')[0][:300],flush=True); bad+=1
print('FAILED' if bad else 'PASS'); sys.exit(bool(bad))
