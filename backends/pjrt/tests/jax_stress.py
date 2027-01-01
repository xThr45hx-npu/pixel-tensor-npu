# TEST ONLY: programs made, used and thrown away many times, so that new programs land in memory that others have used. Every answer is checked; a stopped call counts as wrong. Every call gets other weights, which makes a new NPU program.
import os, sys, time, numpy as np, jax, jax.numpy as jnp; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','export')); import g6jax
f=np.float32; r=np.random.default_rng(int(sys.argv[2]) if len(sys.argv)>2 else 11); bad=n=0; first=''; t0=time.time(); SEC=float(sys.argv[1]) if len(sys.argv)>1 else 25
def g(w,c,x,p): h=jnp.exp(-jnp.abs(x))@w+jnp.sin(x[:,:1]); c=jax.lax.dynamic_update_slice(c,h[None],(0,p,0)); return jnp.where(jnp.arange(c.shape[1])[:,None]<p+x.shape[0],c[0],-1.)*.5,c
j=jax.jit(g,donate_argnums=1)
while time.time()-t0<SEC:
    T,K,N=[int(v) for v in (r.choice([1,2,5,16]),r.choice([64,192,256]),r.choice([64,128,320]))]; w=r.standard_normal((K,N)).astype(f); w=np.round(w/np.abs(w).max(0)*7)*(np.abs(w).max(0)/7); w=w.astype(f); x=r.standard_normal((T,K)).astype(f); p=int(r.integers(0,32-T)); c=jnp.zeros((1,32,N),f)
    for k in range(3):
        n+=1
        try: o,c=j(w,c,x,p); o=np.asarray(o); z=np.zeros((32,N)); z[p:p+T]=np.einsum('ik,kj->ij',np.exp(-np.abs(x.astype(float))),w.astype(float))+np.sin(x[:,:1]); z=np.where(np.arange(32)[:,None]<p+T,z,-1)*.5; e=np.linalg.norm(o-z)/np.linalg.norm(z); ok=e<2e-3; why='%.1e off'%e
        except Exception as q: ok=False; why=str(q).split('\n')[0][:160]; c=jnp.zeros((1,32,N),f)
        bad+=not ok; first=first or ('' if ok else 'call %d: %s'%(n,why))
print('%-4s %d calls, %d wrong or stopped %s'%('OFF' if bad else 'ok',n,bad,first)); print('FAILED' if bad else 'PASS'); sys.exit(bool(bad))
