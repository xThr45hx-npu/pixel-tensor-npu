# TEST ONLY: a real chat model in plain JAX on the NPU: the Llama family as Hugging Face stores it (tested with SmolLM2-360M-Instruct). The whole model is one NPU call per word: word lookup, every layer, the attention caches and the choice of the next word.
# jax_chat.py MODEL_FOLDER ["question" ...]: answers the questions one after the other, in one conversation. Without a question: the fixed one, and the NPU reads the answer that float32 gave (jax_chat_key.json): after each of its words it has to choose the same next one, wherever float32 was clear about it (best score at least 0.5 ahead).
# Needs the package tokenizers. Words of context: ROOM (512).
import os, sys, json, time, numpy as np; H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,os.path.join(H,'..','export'))
import jax, jax.numpy as jnp, g6jax
from tokenizers import Tokenizer
f=np.float32; D=sys.argv[1]; M=int(os.environ.get('ROOM',512)); MANY=64; c=json.load(open(D+'/config.json')); tk=Tokenizer.from_file(D+'/tokenizer.json'); tk=getattr(tk,'compile',lambda:tk)()
W,HD,K,L=c['hidden_size'],c['num_attention_heads'],c['num_key_value_heads'],c['num_hidden_layers']; Z=c.get('head_dim') or W//HD; eps=c['rms_norm_eps']
def tensors(path):                                   # safetensors: a list of names and places, then the numbers
    with open(path,'rb') as q: n=int.from_bytes(q.read(8),'little'); h=json.loads(q.read(n))
    m=np.memmap(path,np.uint8,'r',8+n)
    for k,v in h.items():
        if k=='__metadata__': continue
        a,b=v['data_offsets']; r=m[a:b]; t=v['dtype']
        yield k,((r.view(np.uint16).astype(np.uint32)<<16).view(f) if t=='BF16' else r.view(np.float16).astype(f) if t=='F16' else r.view(f)).reshape(v['shape'])
d=jax.devices()[0]; t0=time.time(); P={k[6:] if k.startswith('model.') else k:jax.device_put(v,d) for s in sorted(os.listdir(D)) if s.endswith('.safetensors') for k,v in tensors(D+'/'+s)}
p=dict(e=P['embed_tokens.weight'],n=P['norm.weight'],l=[{a:P['layers.%d.%s.weight'%(i,b)] for a,b in dict(n1='input_layernorm',q='self_attn.q_proj',k='self_attn.k_proj',v='self_attn.v_proj',o='self_attn.o_proj',n2='post_attention_layernorm',g='mlp.gate_proj',u='mlp.up_proj',w='mlp.down_proj').items()} for i in range(L)])
if not c.get('tie_word_embeddings'): p['h']=P['lm_head.weight']
t=np.outer(np.arange(M),float(c['rope_theta'])**(-np.arange(0,Z,2)/Z)); C,S=[np.concatenate([a]*2,-1).astype(f) for a in (np.cos(t),np.sin(t))]
half=lambda x:jnp.concatenate((-x[...,Z//2:],x[...,:Z//2]),-1); norm=lambda y,w:y*jax.lax.rsqrt(jnp.mean(y*y,-1,keepdims=True)+eps)*w
def step(p,cache,ids,pos,last):                      # ids: words pos, pos + 1, ..; the answer: the likeliest word after number `last` of them, its scores, the caches
    T=ids.shape[0]; x=p['e'][ids][None]; co,si=[jax.lax.dynamic_slice_in_dim(jnp.asarray(a),pos,T,0) for a in (C,S)]; seen=jnp.arange(M)[None,:]<=(pos+jnp.arange(T))[:,None]; new=[]
    for l,(ck,cv) in zip(p['l'],cache):
        h=norm(x,l['n1']); y=lambda w,n:(h@w.T).reshape(1,T,n,Z).transpose(0,2,1,3); q,k,v=y(l['q'],HD),y(l['k'],K),y(l['v'],K); q=q*co+half(q)*si; k=k*co+half(k)*si
        ck=jax.lax.dynamic_update_slice(ck,k,(0,0,pos,0)); cv=jax.lax.dynamic_update_slice(cv,v,(0,0,pos,0)); new.append((ck,cv)); R=lambda y:jnp.repeat(y,HD//K,1)
        a=jax.nn.softmax(jnp.where(seen,q@R(ck).swapaxes(2,3)*Z**-.5,-1e9),-1)@R(cv); x=x+a.transpose(0,2,1,3).reshape(1,T,HD*Z)@l['o'].T; h=norm(x,l['n2']); x=x+(jax.nn.silu(h@l['g'].T)*(h@l['u'].T))@l['w'].T
    s=(norm(jax.lax.dynamic_slice_in_dim(x[0],last,1,0),p['n'])@p.get('h',p['e']).T)[0]; return jnp.argmax(s),s,new
j=jax.jit(step,donate_argnums=1); cache=jax.device_put([tuple(np.zeros((1,K,M,Z),f) for _ in 'kv') for _ in range(L)],d); pos=0; ms=[]
def read(ids):                                       # a text, MANY words per call, the rest filled up (what is behind the text is overwritten later)
    global cache,pos
    for i in range(0,len(ids),MANY): part=ids[i:i+MANY]; w,s,cache=j(p,cache,jnp.asarray(part+[0]*(MANY-len(part)),jnp.int32),pos,len(part)-1); pos+=len(part)
    return int(w)
def write(w,most,stop=()):                           # the answer, word by word
    global cache,pos; o=[w]
    while o[-1] not in stop and len(o)<most and pos+1<M: t=time.time(); w,s,cache=j(p,cache,jnp.asarray([o[-1]],jnp.int32),pos,0); o.append(int(w)); pos+=1; ms.append((time.time()-t)*1e3)
    return o
ask=lambda q,first:tk.encode(('<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n' if first else '\n')+'<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n'%q,add_special_tokens=False).ids
Q='What does a tensor processing unit do? Answer in two sentences.'; KEY=os.path.join(H,'jax_chat_key.json'); end=tk.token_to_id('<|im_end|>'); print('device %s, weights there after %.1f s'%(d,time.time()-t0),flush=True); bad=0
for n,q in enumerate(sys.argv[2:] or [Q]):
    ids=ask(q,n==0); t=time.time(); w=read(ids); t1=time.time()-t; ms.clear(); o=write(w,M,(end,)); print('> %s\n%s\n(%d words read in %.2f s, %d written, median %.1f ms each)'%(q,tk.decode(o),len(ids),t1,len(o),float(np.median(ms or [0]))),flush=True)
if len(sys.argv)<3:
    key=json.load(open(KEY)); A,G=key['answer'],key['gap']; pos=0; w=[read(key['prompt'])]
    for a in A[:-1]: w+=write(a,2)[1:]
    clear=[i for i in range(len(A)) if G[i]>=.5]; hit=sum(w[i]==A[i] for i in clear); bad=ids!=key['prompt'] or hit<len(clear); print('%s: %d of %d clear words as in float32, %d of %d of all words'%('FAILED' if bad else 'PASS',hit,len(clear),sum(x==y for x,y in zip(w,A)),len(A)))
sys.exit(bool(bad))
