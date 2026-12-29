
"""Golden-reference simulator: transformer ops + descriptor execution.

Float reference (not bit-exact RTL). Small synthetic shapes only.
"""
from __future__ import annotations
import math, random
from .descriptor import (OP_DMA_W,OP_DMA_A,OP_RUN,OP_BARRIER,OP_REDUCE,
                         OP_CFG,OP_VEC,VEC_RMSNORM,VEC_ROPE,VEC_KV_APPEND,
                         VEC_ATTENTION,VEC_RESIDUAL,VEC_SWIGLU)

def matvec(W,x): return [sum(w*xi for w,xi in zip(row,x)) for row in W]
def rmsnorm(x,w,eps=1e-6):
    ms=sum(v*v for v in x)/len(x); inv=1.0/math.sqrt(ms+eps)
    return [v*inv*wi for v,wi in zip(x,w)]
def rope(x,pos,theta=10000.0):
    out=list(x); half=len(x)//2
    for i in range(half):
        f=theta**(-2*i/len(x)); c,s=math.cos(pos*f),math.sin(pos*f)
        a,b=x[i],x[i+half]; out[i]=a*c-b*s; out[i+half]=b*c+a*s
    return out
def silu(x): return x/(1.0+math.exp(-x))
def swiglu(gate,up): return [silu(g)*u for g,u in zip(gate,up)]
def softmax(x):
    m=max(x); e=[math.exp(v-m) for v in x]; s=sum(e); return [v/s for v in e]
def add(a,b): return [x+y for x,y in zip(a,b)]

class KVCache:
    def __init__(self,layers,kv_dim):
        self.k=[[ ] for _ in range(layers)]; self.v=[[ ] for _ in range(layers)]
        self.kv_dim=kv_dim
    def append(self,layer,k,v):
        self.k[layer].append(list(k)); self.v[layer].append(list(v))
    def attend(self,layer,q,head_dim):
        # single-head simplification for synthetic shapes (kv_dim==head_dim)
        scale=1.0/math.sqrt(head_dim)
        scores=[sum(qi*ki for qi,ki in zip(q,k))*scale for k in self.k[layer]]
        w=softmax(scores)
        return [sum(w[t]*self.v[layer][t][i] for t in range(len(w)))
                for i in range(len(self.v[layer][0]))]

def run_cycles(k_chunks,batch=1):
    return 1 if k_chunks==0 else k_chunks*batch+6
def reduce_cycles(ntile): return 3+(ntile-1).bit_length()

class DescriptorSimulator:
    """Executes Step programs against a float DDR dict + tile state.

    ddr_weights: {(layer,proj): W rows}; activations carried in
    self.x (hidden vector). This is a semantic harness, not RTL.
    """
    def __init__(self,cfg,weights,norms,kv=None,ntile=8):
        self.cfg=cfg; self.W=weights; self.norms=norms; self.ntile=ntile
        self.kv=kv or KVCache(cfg["layers"],cfg.get("kv_dim",cfg["hidden"]))
        self.x=[0.0]*cfg["hidden"]; self.cycles=0; self.dma_bytes=0
        self.trace=[]; self._proj_out={}; self._attn=None; self._gate=None
    def execute(self,steps,x=None,pos=0):
        if x is not None: self.x=list(x)
        for step in steps:
            d,m=step.desc,step.meta; kind=m.get("kind","")
            self.trace.append(kind or str(d.op))
            if d.op==OP_CFG: self.cycles+=2
            elif d.op in (OP_DMA_W,OP_DMA_A):
                self.dma_bytes+=d.len_words*8; self.cycles+=max(1,d.len_words//8)
            elif d.op==OP_RUN:
                self.cycles+=run_cycles(d.len_words,d.batch)+5
                layer=m.get("layer",0); proj=m["proj"]
                src=self._run_input(proj)
                self._proj_out[proj]=matvec(self.W[(layer,proj)],src)
            elif d.op==OP_REDUCE: self.cycles+=reduce_cycles(self.ntile)
            elif d.op==OP_BARRIER: self.cycles+=2
            elif d.op==OP_VEC: self._vec(d,m,pos)
            else: raise ValueError(f"sim: bad op {d.op}")
        return self.x
    def _run_input(self,proj):
        if proj in ("Q","K","V"): return self._normed
        if proj=="O": return self._attn
        if proj in ("GATE","UP"): return self._normed
        if proj=="DOWN": return self._swiglu
        return self.x  # LM_HEAD
    def _vec(self,d,m,pos):
        stage=d.aux64&0xFF; layer=m.get("layer",0); self.cycles+=16
        if stage==VEC_RMSNORM:
            key="attn" if m.get("kind")=="rmsnorm_attn" else \
                "ffn" if m.get("kind")=="rmsnorm_ffn" else "final"
            w=self.norms.get((layer,key)) or [1.0]*len(self.x)
            self._normed=rmsnorm(self.x,w)
            if key=="final": self.x=self._normed
        elif stage==VEC_ROPE:
            self._proj_out["Q"]=rope(self._proj_out["Q"],pos)
            self._proj_out["K"]=rope(self._proj_out["K"],pos)
        elif stage==VEC_KV_APPEND:
            self.kv.append(layer,self._proj_out["K"],self._proj_out["V"])
        elif stage==VEC_ATTENTION:
            self._attn=self.kv.attend(layer,self._proj_out["Q"],
                                      self.cfg.get("head_dim",self.cfg["hidden"]))
        elif stage==VEC_SWIGLU:
            self._swiglu=swiglu(self._proj_out["GATE"],self._proj_out["UP"])
        elif stage==VEC_RESIDUAL:
            src=self._proj_out.get("DOWN") if "DOWN" in self._proj_out and \
                self.trace.count("residual")>1 else self._proj_out.get("O")
            if src is not None: self.x=add(self.x,src)
        else: raise ValueError(f"sim: bad VEC stage {stage}")

def synthetic_model(cfg,seed=7):
    rng=random.Random(seed); hidden=cfg["hidden"]; kv=cfg.get("kv_dim",hidden)
    ffn=cfg["ffn"]; vocab=cfg["vocab"]
    def mat(rows,cols,scale=0.35):
        return [[rng.gauss(0,scale/math.sqrt(cols)) for _ in range(cols)]
                for _ in range(rows)]
    W={}; norms={}
    shapes={"Q":(hidden,hidden),"K":(kv,hidden),"V":(kv,hidden),
            "O":(hidden,hidden),"GATE":(ffn,hidden),"UP":(ffn,hidden),
            "DOWN":(hidden,ffn)}
    for layer in range(cfg["layers"]):
        for proj,(r,c) in shapes.items(): W[(layer,proj)]=mat(r,c)
        norms[(layer,"attn")]=[1.0]*hidden; norms[(layer,"ffn")]=[1.0]*hidden
    W[(0,"LM_HEAD")]=mat(vocab,hidden)
    embed=mat(vocab,hidden)
    return W,norms,embed

TINY_CFG={"hidden":32,"kv_dim":32,"head_dim":32,"ffn":64,"layers":2,"vocab":64}

def decode_demo(n_tokens=8,prompt=(1,2,3),seed=7):
    """Synthetic end-to-end decode via descriptor programs. Greedy."""
    from .descriptor import build_decode_program
    cfg=dict(TINY_CFG); W,norms,embed=synthetic_model(cfg,seed)
    # LM_HEAD keyed by layer in simulator: alias for each layer index used
    sim=DescriptorSimulator(cfg,W,norms,ntile=8)
    tokens=list(prompt); pos=0
    # prefill prompt positions (KV fill), then generate
    for tok in prompt:
        steps=build_decode_program(cfg,ntile=8,pos=pos,ctx_len=pos+1)
        # strip LM_HEAD run for prefill except keep program shape simple:
        sim.execute(steps,x=embed[tok],pos=pos); pos+=1
    generated=[]
    for _ in range(n_tokens):
        steps=build_decode_program(cfg,ntile=8,pos=pos,ctx_len=pos+1)
        # final norm applied in sim; lm_head computed from W alias
        sim.execute(steps,x=embed[tokens[-1]],pos=pos)
        logits=matvec(W[(0,"LM_HEAD")],sim.x)
        nxt=max(range(len(logits)),key=lambda i:logits[i])
        generated.append(nxt); tokens.append(nxt); pos+=1
    return {"prompt":list(prompt),"generated":generated,"tokens":tokens,
            "cycles":sim.cycles,"dma_bytes":sim.dma_bytes,
            "trace_steps":len(sim.trace)}
