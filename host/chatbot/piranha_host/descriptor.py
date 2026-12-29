
"""256-bit Piranha descriptor encode/decode + layer program builder.

Field layout exactly as docs/DESCRIPTOR-ISA.md in piranha repo.
"""
from __future__ import annotations
from dataclasses import dataclass, field

OP_DMA_W,OP_DMA_A,OP_RUN,OP_BARRIER,OP_REDUCE,OP_CFG,OP_VEC=1,2,3,4,5,6,7
OP_NAMES={1:"DMA_W",2:"DMA_A",3:"RUN",4:"BARRIER",5:"REDUCE",6:"CFG",7:"VEC"}
VEC_RMSNORM,VEC_ROPE,VEC_KV_APPEND,VEC_ATTENTION,VEC_RESIDUAL,VEC_SWIGLU=1,2,3,4,5,6
FLAG_WIDE_MASK=0x20
LAYER_PROJS=("Q","K","V","O","GATE","UP","DOWN")
LAYER_RUN_EVENTS={"Q":0x91,"K":0x92,"V":0x93,"O":0x94,"GATE":0x95,"UP":0x96,"DOWN":0x97}

@dataclass
class Descriptor:
    op:int; tile_mask:int=0; len_words:int=0; dst_addr32:int=0
    src_addr64:int=0; event_id:int=0; expert_id:int=0; batch:int=1
    flags:int=0; aux64:int=0
    def validate(self,ntile=8):
        if self.op not in OP_NAMES: raise ValueError(f"bad op {self.op}")
        if self.op in (OP_DMA_W,OP_DMA_A,OP_RUN,OP_REDUCE,OP_VEC) and self.tile_mask==0:
            raise ValueError("mask must be nonzero")
        if self.tile_mask>>ntile: raise ValueError("mask bits >= NTILE")
        if self.op==OP_RUN and not 1<=self.batch<=8: raise ValueError("RUN batch 1..8")
        return self
    def encode(self,ntile=32)->int:
        self.validate(ntile)
        wide = self.tile_mask>0xFF
        flags=self.flags|(FLAG_WIDE_MASK if wide else 0)
        v=self.op|(self.tile_mask&0xFF)<<8|(self.len_words&0xFFFF)<<16
        v|=(self.dst_addr32&0xFFFFFFFF)<<32|(self.src_addr64&0xFFFFFFFFFFFFFFFF)<<64
        if wide: v|=((self.tile_mask>>8)&0xFFFFFF)<<128
        v|=(self.event_id&0xFF)<<160|(self.expert_id&0xFF)<<168
        v|=(self.batch&0xFF)<<176|(flags&0xFF)<<184
        v|=(self.aux64&0xFFFFFFFFFFFFFFFF)<<192
        return v
    def to_bytes(self,ntile=32): return self.encode(ntile).to_bytes(32,"little")
    @classmethod
    def decode(cls,data):
        v=int.from_bytes(data,"little") if isinstance(data,(bytes,bytearray)) else data
        flags=(v>>184)&0xFF; mask=(v>>8)&0xFF
        if flags&FLAG_WIDE_MASK:
            if (v>>152)&0xFF: raise ValueError("wide reserved bits nonzero")
            mask|=((v>>128)&0xFFFFFF)<<8
        return cls(op=v&0xFF,tile_mask=mask,len_words=(v>>16)&0xFFFF,
                   dst_addr32=(v>>32)&0xFFFFFFFF,src_addr64=(v>>64)&0xFFFFFFFFFFFFFFFF,
                   event_id=(v>>160)&0xFF,expert_id=(v>>168)&0xFF,
                   batch=(v>>176)&0xFF,flags=flags,aux64=(v>>192)&0xFFFFFFFFFFFFFFFF)
    def __repr__(self):
        return (f"<{OP_NAMES.get(self.op,self.op)} mask={self.tile_mask:#x} "
                f"len={self.len_words} dst={self.dst_addr32:#x} src={self.src_addr64:#x} "
                f"ev={self.event_id:#x} batch={self.batch} aux={self.aux64:#x}>")

@dataclass
class Step:
    desc:Descriptor
    meta:dict=field(default_factory=dict)  # host-side only: proj/rows/shape

def _vec(stage,param=0,mask=0xFF,event=0):
    return Descriptor(OP_VEC,tile_mask=mask,event_id=event,
                      aux64=(stage&0xFF)|((param&0xFFFF)<<16))

def build_layer_program(cfg,layer=0,ntile=8,weight_base=0,kv_base=0,
                        pos=0,ctx_len=1,batch=1):
    """One decode transformer layer, mirroring piranha_layer_seq order:
    CFG kv -> RMSNorm -> DMA_A -> Q,K,V -> RoPE -> KV-append ->
    attention -> O -> residual -> RMSNorm -> gate,up -> SwiGLU ->
    down -> residual -> REDUCE -> BARRIER.
    cfg keys: hidden, kv_dim, ffn. Weight layout: proj p, tile t at
    weight_base + ((p*ntile)+t)*k_chunks*8 (descriptor ISA doc).
    """
    hidden=cfg["hidden"]; kv=cfg.get("kv_dim",hidden); ffn=cfg["ffn"]
    shapes={"Q":(hidden,hidden),"K":(kv,hidden),"V":(kv,hidden),
            "O":(hidden,hidden),"GATE":(ffn,hidden),"UP":(ffn,hidden),
            "DOWN":(hidden,ffn)}
    mask=(1<<ntile)-1; steps=[]; ev=0x80
    def add(d,**meta): steps.append(Step(d,meta))
    add(Descriptor(OP_CFG,src_addr64=kv_base,aux64=1),kind="cfg_kv",layer=layer)
    add(_vec(VEC_RMSNORM,hidden,mask),kind="rmsnorm_attn",layer=layer)
    add(Descriptor(OP_DMA_A,tile_mask=mask,len_words=(hidden+7)//8),kind="dma_a",layer=layer)
    def proj(name):
        rows,k=shapes[name]; k_chunks=(k+15)//16; p=LAYER_PROJS.index(name)
        per_tile=(rows+ntile-1)//ntile
        for t in range(ntile):
            src=weight_base+((p*ntile)+t)*k_chunks*8
            add(Descriptor(OP_DMA_W,tile_mask=1<<t,len_words=k_chunks*per_tile,
                           dst_addr32=0,src_addr64=src),
                kind="dma_w",proj=name,tile=t,layer=layer)
        add(Descriptor(OP_RUN,tile_mask=mask,len_words=k_chunks,batch=batch,
                       event_id=LAYER_RUN_EVENTS[name],
                       dst_addr32=weight_base+p*ntile*k_chunks*8),
            kind="run",proj=name,rows=rows,k=k,layer=layer)
    for name in ("Q","K","V"): proj(name)
    add(_vec(VEC_ROPE,hidden,mask),kind="rope",layer=layer,pos=pos)
    add(Descriptor(OP_VEC,tile_mask=mask,src_addr64=kv_base,
                   aux64=VEC_KV_APPEND|(pos<<16)),kind="kv_append",layer=layer,pos=pos)
    add(_vec(VEC_ATTENTION,ctx_len,mask),kind="attention",layer=layer,ctx_len=ctx_len)
    proj("O")
    add(_vec(VEC_RESIDUAL,hidden,mask),kind="residual",layer=layer)
    add(_vec(VEC_RMSNORM,hidden,mask),kind="rmsnorm_ffn",layer=layer)
    proj("GATE"); proj("UP")
    add(_vec(VEC_SWIGLU,ffn,mask),kind="swiglu",layer=layer)
    proj("DOWN")
    add(_vec(VEC_RESIDUAL,hidden,mask),kind="residual",layer=layer)
    add(Descriptor(OP_REDUCE,tile_mask=mask),kind="reduce",layer=layer)
    add(Descriptor(OP_BARRIER,tile_mask=mask,event_id=0xFF),kind="barrier",layer=layer)
    return steps

def build_decode_program(cfg,ntile=8,weight_base=0,kv_base=0,pos=0,ctx_len=1):
    """Full decode step: all layers + final norm + lm_head projection."""
    steps=[]
    layer_stride=1<<24
    for layer in range(cfg["layers"]):
        steps+=build_layer_program(cfg,layer,ntile,
                                   weight_base+layer*layer_stride,kv_base,pos,ctx_len)
    mask=(1<<ntile)-1; hidden=cfg["hidden"]; vocab=cfg["vocab"]
    steps.append(Step(_vec(VEC_RMSNORM,hidden,mask),{"kind":"rmsnorm_final"}))
    k_chunks=(hidden+15)//16
    steps.append(Step(Descriptor(OP_RUN,tile_mask=mask,len_words=k_chunks,
                                 event_id=0x98,dst_addr32=weight_base+cfg["layers"]*layer_stride),
                      {"kind":"run","proj":"LM_HEAD","rows":vocab,"k":hidden}))
    steps.append(Step(Descriptor(OP_BARRIER,tile_mask=mask,event_id=0xFF),
                      {"kind":"barrier"}))
    return steps

def program_bytes(steps,ntile=32):
    return b"".join(s.desc.to_bytes(ntile) for s in steps)
