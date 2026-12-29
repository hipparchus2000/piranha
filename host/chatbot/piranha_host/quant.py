
"""Q4_K_M -> Piranha FP4 (E2M1) block-scale conversion.

Piranha tile format (mirrors shared/golden.py): FP4 E2M1 weights,
per-group block scales outside the tile. Group = 32 weights, one
FP16 scale per group. Packed: low nibble = even index.
"""
from __future__ import annotations
import math, struct

FP4_VALUES=[0.0,0.5,1.0,1.5,2.0,3.0,4.0,6.0]  # magnitude by code&7
GROUP=32

def dec_fp4(code:int)->float:
    if not 0<=code<=15: raise ValueError(code)
    v=FP4_VALUES[code&7]
    return -v if code&8 else v

def enc_fp4(x:float)->int:
    sign=8 if math.copysign(1,x)<0 else 0; ax=abs(x)
    best=min(range(8),key=lambda c:abs(FP4_VALUES[c]-ax))
    return sign|best

def quantize_group(values):
    """values: list[float] len<=GROUP -> (packed bytes, scale float)."""
    m=max((abs(v) for v in values),default=0.0)
    scale=m/6.0 if m>0 else 1.0
    codes=[enc_fp4(v/scale) for v in values]
    while len(codes)%2: codes.append(0)
    packed=bytes(codes[i]|(codes[i+1]<<4) for i in range(0,len(codes),2))
    return packed,scale

def dequantize_group(packed:bytes,scale:float,n:int):
    out=[]
    for i in range(n):
        byte=packed[i//2]; code=(byte&0xF) if i%2==0 else (byte>>4)
        out.append(dec_fp4(code)*scale)
    return out

def quantize_tensor(values,group=GROUP):
    """-> (packed FP4 bytes, scales list[float], stats dict)."""
    packed=bytearray(); scales=[]; max_err=0.0; sq=0.0
    for i in range(0,len(values),group):
        chunk=list(values[i:i+group])
        p,s=quantize_group(chunk); packed+=p; scales.append(s)
        rec=dequantize_group(p,s,len(chunk))
        for a,b in zip(chunk,rec):
            e=abs(a-b); max_err=max(max_err,e); sq+=e*e
    stats={"n":len(values),"groups":len(scales),"packed_bytes":len(packed),
           "scale_bytes":len(scales)*2,"total_bytes":len(packed)+len(scales)*2,
           "bytes_per_weight":(len(packed)+len(scales)*2)/max(1,len(values)),
           "max_abs_err":max_err,"rmse":math.sqrt(sq/max(1,len(values)))}
    return bytes(packed),scales,stats

def dequantize_tensor(packed,scales,n,group=GROUP):
    out=[]; per=group//2
    for gi,s in enumerate(scales):
        take=min(group,n-len(out))
        out+=dequantize_group(packed[gi*per:(gi+1)*per],s,take)
    return out[:n]

# ---- Q4_K block dequantisation (ggml layout, 256 weights / 144 bytes) ----
def _f16(b): return struct.unpack("<e",b)[0]
def _scale_min_k4(j,scales):
    if j<4: return scales[j]&63, scales[j+4]&63
    return ((scales[j+4]&0xF)|((scales[j-4]>>6)<<4),
            (scales[j+4]>>4)|((scales[j]>>6)<<4))
def dequant_q4k_block(block:bytes):
    if len(block)!=144: raise ValueError(f"Q4_K block {len(block)} != 144")
    d=_f16(block[0:2]); dmin=_f16(block[2:4]); scales=block[4:16]; qs=block[16:144]
    out=[0.0]*256; qi=0
    for j in range(8):
        sc,mn=_scale_min_k4(j,scales)
        for half in range(2):
            # ggml order: sub-blocks of 32, low nibbles then high nibbles
            idx=j*32+half*16
            for l in range(16):
                q=qs[qi+l]
                nib=(q&0xF) if half==0 else (q>>4)
                out[idx+l]=d*sc*nib-dmin*mn
        qi+=16
    return out

def dequant_q4k(data:bytes,n:int):
    out=[]
    for i in range(0,len(data),144): out+=dequant_q4k_block(data[i:i+144])
    return out[:n]

def convert_q4k_tensor(data:bytes,n:int):
    """Q4_K bytes -> Piranha FP4 packed + FP16 scales + stats."""
    vals=dequant_q4k(data,n)
    packed,scales,stats=quantize_tensor(vals)
    stats["source_bytes"]=len(data); stats["source"]="Q4_K"
    return packed,scales,stats

def conversion_plan(gguf,base_addr=0,align=4096):
    """Address plan for resident weights in Tang DDR3. Plan only."""
    plan=[]; addr=base_addr
    for t in gguf.tensors:
        addr=(addr+align-1)//align*align
        if t.type_name=="Q4_K":
            groups=(t.n_elems+GROUP-1)//GROUP
            size=groups*(GROUP//2)+groups*2
            kind="fp4-from-q4k"
        elif t.type_name in ("F32","F16","BF16"):
            size=t.n_bytes; kind="copy-as-is (norms/embeddings review)"
        else:
            size=t.n_bytes; kind=f"unsupported:{t.type_name}"
        plan.append({"name":t.name,"dims":t.dims,"src_type":t.type_name,
                     "kind":kind,"ddr_addr":addr,"ddr_bytes":size})
        addr+=size
    return {"tensors":plan,"total_bytes":addr-base_addr,
            "fits_1gb":(addr-base_addr)<1024**3}
