# TEST ONLY: every step the plug-in's README lists, through jax.jit, against the same calculation in float64 (numpy, before the NPU is used). The matrix lies on the 4-bit grid of the NPU.
import sys, math, numpy as np
r=np.random.default_rng(3); f=np.float32; x=r.standard_normal((16,256)).astype(f); y=r.standard_normal((16,256)).astype(f); p=np.abs(x)+f(.5); w=r.standard_normal((256,512)).astype(f)
q=np.abs(w).max(0,keepdims=True)/7; w=(np.round(w/q)*q).astype(f); v=r.standard_normal(256).astype(f); X,Y,Q,V,D=[i.astype(np.float64) for i in (x,y,p,v,w)]
import jax, jax.numpy as jnp
from jax import lax
C=[('add',lambda a,b:a+b,(x,y),X+Y),('subtract',lambda a,b:a-b,(x,y),X-Y),('multiply',lambda a,b:a*b,(x,y),X*Y),('divide',lambda a,b:a/b,(x,p),X/Q),('negate',lambda a,b:b-(-a),(x,y),Y+X),('1/sqrt',lambda a:lax.rsqrt(a),(p,),1/np.sqrt(Q)),
   ('sine',jnp.sin,(x,),np.sin(X)),('cosine',lambda a:jnp.cos(a*40),(x,),np.cos(X*f(40))),('exp',jnp.exp,(x,),np.exp(X)),('log',jnp.log,(p,),np.log(Q)),('tanh',jnp.tanh,(x,),np.tanh(X)),('GELU, exact',lambda a:jax.nn.gelu(a,approximate=False),(x,),X*.5*(1+np.vectorize(math.erf)(X/math.sqrt(2)))),('where',lambda a,b:jnp.where(a>b,a,0.),(x,y),np.where(X>Y,X,0)),
   ('constant',lambda a:a*2.5+1,(x,),X*2.5+1),('broadcast',lambda a:a*v,(x,),X*V),('reshape',lambda a,b:(a.reshape(8,512)+b.reshape(8,512)).reshape(16,256),(x,y),X+Y),('transpose',lambda a,b:a.T+b.T,(x,y),(X+Y).T),
   ('matrix, 4 bit',lambda a:a@w,(x,),np.einsum('ik,kj->ij',X,D)),('norm + matrix',lambda a:(a*v)@w+1,(x,),np.einsum('ik,kj->ij',X*V,D)+1)]
d=jax.devices()[0]; print('device',d,jax.__version__,flush=True); bad=0; e=lambda a,b:float(np.linalg.norm(a-b)/np.linalg.norm(b))
for n,g,a,want in C:
    try: k=jax.jit(g); o=np.asarray(k(*[jax.device_put(i,d) for i in a])); m=e(o,want); s=all(np.asarray(k(*a)).tobytes()==o.tobytes() for _ in range(5)); t='%.1e%s'%(m,'' if s else ', NOT THE SAME EVERY TIME'); ok=m<1e-3 and s
    except Exception as x_: t='stopped: '+str(x_).split('\n')[0][:200]; ok=False
    bad+=not ok; print('%-4s %-14s relative difference %s'%('ok' if ok else 'OFF',n,t),flush=True)
c=x.copy(); c[3,:9]+=2; m=e(np.asarray(jax.jit(lambda a:a@w)(c)),next(q[3] for q in C if q[0]=='matrix, 4 bit')); bad+=m<1e-2; print('%-4s control: another input must give another answer: %.1e'%('ok' if m>1e-2 else 'OFF',m),flush=True)
try: np.asarray(jax.jit(lax.cbrt)(x)); print('OFF  cube root: no error'); bad+=1
except Exception as x_: t=str(x_).split('\n')[0]; ok='cbrt' in t; bad+=not ok; print('%-4s a step that is not built is an error with its name: %s'%('ok' if ok else 'OFF',t[:110]))
print('FAILED' if bad else 'PASS'); sys.exit(bool(bad))
