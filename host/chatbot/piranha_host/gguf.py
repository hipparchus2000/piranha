
"""GGUF header / metadata / tensor-directory parser (stdlib only).

Parses the container only; tensor data is not loaded unless asked.
Reference format: GGUF v2/v3, little-endian.
"""
from __future__ import annotations
import struct
from dataclasses import dataclass, field

GGUF_MAGIC = b"GGUF"
# metadata value types
T_UINT8,T_INT8,T_UINT16,T_INT16,T_UINT32,T_INT32,T_FLOAT32,T_BOOL,T_STRING,T_ARRAY,T_UINT64,T_INT64,T_FLOAT64 = range(13)
_SCALAR = {T_UINT8:("<B",1),T_INT8:("<b",1),T_UINT16:("<H",2),T_INT16:("<h",2),
           T_UINT32:("<I",4),T_INT32:("<i",4),T_FLOAT32:("<f",4),T_BOOL:("<B",1),
           T_UINT64:("<Q",8),T_INT64:("<q",8),T_FLOAT64:("<d",8)}
# ggml tensor types (subset relevant here + common)
GGML_TYPES = {0:"F32",1:"F16",2:"Q4_0",3:"Q4_1",6:"Q5_0",7:"Q5_1",8:"Q8_0",
              9:"Q8_1",10:"Q2_K",11:"Q3_K",12:"Q4_K",13:"Q5_K",14:"Q6_K",
              15:"Q8_K",16:"IQ2_XXS",17:"IQ2_XS",18:"IQ3_XXS",19:"IQ1_S",
              20:"IQ4_NL",21:"IQ3_S",22:"IQ2_S",23:"IQ4_XS",24:"I8",25:"I16",
              26:"I32",27:"I64",28:"F64",29:"IQ1_M",30:"BF16"}
# bytes per element-block: (block_elems, block_bytes)
GGML_BLOCK = {"F32":(1,4),"F16":(1,2),"BF16":(1,2),"Q4_0":(32,18),"Q4_1":(32,20),
              "Q5_0":(32,22),"Q5_1":(32,24),"Q8_0":(32,34),"Q2_K":(256,84),
              "Q3_K":(256,110),"Q4_K":(256,144),"Q5_K":(256,176),"Q6_K":(256,210),
              "Q8_K":(256,292),"I8":(1,1),"I16":(1,2),"I32":(1,4),"I64":(1,8),"F64":(1,8)}

@dataclass
class TensorInfo:
    name: str
    dims: tuple
    type_id: int
    offset: int
    @property
    def type_name(self): return GGML_TYPES.get(self.type_id, f"TYPE{self.type_id}")
    @property
    def n_elems(self):
        n=1
        for d in self.dims: n*=d
        return n
    @property
    def n_bytes(self):
        be,bb = GGML_BLOCK.get(self.type_name,(1,4))
        return (self.n_elems//be)*bb

@dataclass
class GGUFFile:
    version: int
    metadata: dict = field(default_factory=dict)
    tensors: list = field(default_factory=list)
    data_offset: int = 0
    alignment: int = 32
    def tensor(self,name):
        for t in self.tensors:
            if t.name==name: return t
        raise KeyError(name)
    def qwen_config(self):
        m=self.metadata; arch=m.get("general.architecture","qwen2")
        def g(key,default=None): return m.get(f"{arch}.{key}",default)
        return {
          "architecture":arch,
          "name":m.get("general.name"),
          "block_count":g("block_count"), "context_length":g("context_length"),
          "embedding_length":g("embedding_length"),
          "feed_forward_length":g("feed_forward_length"),
          "attention_head_count":g("attention.head_count"),
          "attention_head_count_kv":g("attention.head_count_kv"),
          "attention_layer_norm_rms_epsilon":g("attention.layer_norm_rms_epsilon"),
          "rope_freq_base":g("rope.freq_base"),
          "vocab_size":g("vocab_size") or len(m.get("tokenizer.ggml.tokens",[]) or []),
          "file_type":m.get("general.file_type"),
          "quantization_version":m.get("general.quantization_version"),
        }

class _Reader:
    def __init__(self,data): self.d=data; self.p=0
    def take(self,n):
        if self.p+n>len(self.d): raise ValueError("truncated GGUF")
        b=self.d[self.p:self.p+n]; self.p+=n; return b
    def u32(self): return struct.unpack("<I",self.take(4))[0]
    def u64(self): return struct.unpack("<Q",self.take(8))[0]
    def string(self):
        n=self.u64(); return self.take(n).decode("utf-8","replace")
    def value(self,t):
        if t==T_STRING: return self.string()
        if t==T_ARRAY:
            et=self.u32(); n=self.u64(); return [self.value(et) for _ in range(n)]
        fmt,n=_SCALAR[t]; v=struct.unpack(fmt,self.take(n))[0]
        return bool(v) if t==T_BOOL else v

def parse_gguf(data: bytes) -> GGUFFile:
    r=_Reader(data)
    if r.take(4)!=GGUF_MAGIC: raise ValueError("bad GGUF magic")
    version=r.u32()
    if version not in (2,3): raise ValueError(f"unsupported GGUF version {version}")
    n_tensors=r.u64(); n_kv=r.u64()
    meta={}
    for _ in range(n_kv):
        k=r.string(); t=r.u32(); meta[k]=r.value(t)
    tensors=[]
    for _ in range(n_tensors):
        name=r.string(); nd=r.u32()
        dims=tuple(r.u64() for _ in range(nd))
        type_id=r.u32(); offset=r.u64()
        tensors.append(TensorInfo(name,dims,type_id,offset))
    alignment=int(meta.get("general.alignment",32) or 32)
    data_offset=(r.p+alignment-1)//alignment*alignment
    return GGUFFile(version,meta,tensors,data_offset,alignment)

def load_gguf(path) -> GGUFFile:
    with open(path,"rb") as f: return parse_gguf(f.read())

def tensor_bytes(data: bytes, gguf: GGUFFile, t: TensorInfo) -> bytes:
    start=gguf.data_offset+t.offset
    return data[start:start+t.n_bytes]
