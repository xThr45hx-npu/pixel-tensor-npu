# TEST ONLY: an attention cache that stays on the NPU, in a small decoder (1,000 words, width 192, 6 / 2 heads, cache of 64 words), against the same calculation over the whole text in float64.
# A prompt of 16 words goes through one program, then word by word through another one: both work in the same cache. Also: two texts taking turns, without donate_argnums, and looking at a cache in between.
import os, sys, numpy as np; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','export'))
f=np.float32; D,H,K,M=192,6,2,64; Z=D//H; V=1000; r=np.random.default_rng(7); W=lambda a,b:(r.standard_normal((a,b))*a**-.5).astype(f)
P=dict(e=r.standard_normal((V,D)).astype(f),n=(1+.1*r.standard_normal(D)).astype(f),q=W(D,D),k=W(D,K*Z),v=W(D,K*Z),o=W(D,D)); t=np.outer(np.arange(M),1e4**(-np.arange(0,Z,2)/Z)); C,S=np.concatenate([np.cos(t)]*2,-1).astype(f),np.concatenate([np.sin(t)]*2,-1).astype(f); X=[r.integers(0,V,40) for _ in range(2)]
def key(ids):                                        # the whole text at once, no cache
    p={a:b.astype(np.float64) for a,b in P.items()}; n=len(ids); m=lambda a,b:np.einsum('ik,kj->ij',a,b); norm=lambda y:y/np.sqrt((y*y).mean(-1,keepdims=True)+1e-5)*p['n']; x=p['e'][ids]; h=norm(x); q,k,v=[m(h,p[a]).reshape(n,-1,Z).transpose(1,0,2) for a in 'qkv']; c,s=C[:n].astype(float),S[:n].astype(float)
    R=lambda y:y*c+np.concatenate((-y[...,Z//2:],y[...,:Z//2]),-1)*s; q,k=R(q),R(k); k,v=[np.repeat(y,H//K,0) for y in (k,v)]; a=np.einsum('hik,hjk->hij',q,k)*Z**-.5+np.triu(np.full((n,n),-1e9),1); a=np.exp(a-a.max(-1,keepdims=True)); a/=a.sum(-1,keepdims=True); return m(norm(x+m(np.einsum('hij,hjk->hik',a,v).transpose(1,0,2).reshape(n,D),p['o'])),p['e'].T)
A=[key(i) for i in X]
import jax, jax.numpy as jnp, g6jax
half=lambda x:jnp.concatenate((-x[...,Z//2:],x[...,:Z//2]),-1)
def step(p,ck,cv,ids,pos):
    T=ids.shape[0]; x=p['e'][ids][None]; norm=lambda y:y*jax.lax.rsqrt(jnp.mean(y*y,-1,keepdims=True)+1e-5)*p['n']; h=norm(x); c,s=[jax.lax.dynamic_slice_in_dim(jnp.asarray(a),pos,T,0) for a in (C,S)]; y=lambda w,n:(h@w).reshape(1,T,n,Z).transpose(0,2,1,3); q,k,v=y(p['q'],H),y(p['k'],K),y(p['v'],K); q=q*c+half(q)*s; k=k*c+half(k)*s
    ck=jax.lax.dynamic_update_slice(ck,k,(0,0,pos,0)); cv=jax.lax.dynamic_update_slice(cv,v,(0,0,pos,0)); R=lambda y:jnp.repeat(y,H//K,1); m=jnp.arange(M)[None,:]<=(pos+jnp.arange(T))[:,None]; a=jax.nn.softmax(jnp.where(m,q@R(ck).swapaxes(2,3)*Z**-.5,-1e9),-1)@R(cv)
    l=(norm(x+a.transpose(0,2,1,3).reshape(1,T,D)@p['o'])[0])@p['e'].T; return l,jnp.argmax(l,-1),ck,cv
d=jax.devices()[0]; p=jax.device_put(P,d); bad=0; e=lambda a,b:float(np.linalg.norm(a-b)/np.linalg.norm(b)); new=lambda:(jnp.zeros((1,K,M,Z),f),jnp.zeros((1,K,M,Z),f)); print('device',d,flush=True)
def show(n,ok,t): global bad; bad+=not ok; print('%-4s %-46s %s'%('ok' if ok else 'OFF',n,t),flush=True)
def text(j,i,ck,cv,a,b,T): out=[]; w=[]; [ (lambda z:(out.append(np.asarray(z[0])),w.append(np.asarray(z[1])),caches.__setitem__(i,z[2:])))(j(p,*caches[i],jnp.asarray(X[i][q:q+T],jnp.int32),q)) for q in range(a,b,T)]; return np.concatenate(out),np.concatenate(w)
try:
    j=jax.jit(step,donate_argnums=(1,2)); caches={0:new(),1:new()}; o,w=text(j,0,None,None,0,16,16); show('prompt, 16 words at once',e(o,A[0][:16])<2e-2,'%.1e'%e(o,A[0][:16])); o,w=text(j,0,None,None,16,40,1); show('24 words, one by one, from the same cache',e(o,A[0][16:])<2e-2,'%.1e'%e(o,A[0][16:])); show('the likeliest word, picked on the NPU',(w==o.argmax(-1)).all(),'%d of %d'%((w==o.argmax(-1)).sum(),len(w)))
    old=caches[0][0]; j(p,*caches[0],jnp.asarray(X[0][:1],jnp.int32),40); show('a cache that was given away is gone',old.is_deleted(),'')
    for n,g in (('with donate_argnums',j),('without',jax.jit(step))):
        caches={0:new(),1:new()}; o=[[],[]]
        for q in range(0,20,2):
            for i in (0,1): o[i].append(text(g,i,None,None,q,q+2,2 if n=='without' else 1)[0])
        m=max(e(np.concatenate(o[i]),A[i][:20]) for i in (0,1)); show('two texts taking turns, '+n,m<2e-2,'%.1e'%m)
    k=np.asarray(caches[0][0]); show('the cache read by the CPU: 20 words in it, then 0',(np.abs(k[0,:,:20]).sum((0,2))>0).all() and not k[0,:,20:].any(),''); k2=jnp.asarray(caches[0][0])+1; show('the cache as input of another program',e(np.asarray(k2),k+1)<1e-6,'%.0e'%e(np.asarray(k2),k+1))
except Exception as x_: show('stopped',False,str(x_).split('\n')[0][:400])
print('FAILED' if bad else 'PASS'); sys.exit(bool(bad))
