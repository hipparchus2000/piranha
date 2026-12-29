
"""Cycle / bandwidth model. ESTIMATES, not measurements.

Acceptance (Jeff, 26 Dec 2026): 1-13 tokens/sec is fine for a
demonstration. 0.5B should sit comfortably in range; 1.5B at the
low end is acceptable for a demo. No over-optimisation for v1.
"""
from __future__ import annotations

MODELS={
 "Qwen2.5-0.5B":{"params":494e6,"hidden":896,"layers":24,"ffn":4864,"vocab":151936},
 "Qwen2.5-1.5B":{"params":1544e6,"hidden":1536,"layers":28,"ffn":8960,"vocab":151936},
}
CLOCK_HZ=48.048e6       # measured Fmax, stage1 NTILE=8 (not clean 50MHz closure)
LANES_FP4=16            # MACs/cycle/tile in golden model (LANES=16)
BYTES_PER_WEIGHT=0.53   # FP4 + group scales, golden.py basis

def estimate(model,ntile=8,ddr_gbs=4.0,efficiency=0.55):
    m=MODELS[model]
    weight_bytes=m["params"]*BYTES_PER_WEIGHT
    bw_tok=ddr_gbs*1e9/weight_bytes
    compute_tok=ntile*LANES_FP4*CLOCK_HZ/m["params"]
    raw=min(bw_tok,compute_tok)
    return {"model":model,"ntile":ntile,"ddr_gbs":ddr_gbs,
            "efficiency":efficiency,"weight_mb":weight_bytes/1e6,
            "bw_bound_tok_s":bw_tok,"compute_bound_tok_s":compute_tok,
            "bound":"bandwidth" if bw_tok<compute_tok else "compute",
            "est_tok_s":raw*efficiency}

def table():
    rows=[]
    for model in MODELS:
        for ntile in (8,16):
            for ddr in (2.0,4.0,6.0):
                lo=estimate(model,ntile,ddr,0.40)
                mid=estimate(model,ntile,ddr,0.55)
                hi=estimate(model,ntile,ddr,0.70)
                rows.append((model,ntile,ddr,lo["est_tok_s"],
                             mid["est_tok_s"],hi["est_tok_s"],mid["bound"]))
    return rows

def format_table():
    out=["ESTIMATES (efficiency 0.40 / 0.55 / 0.70 applied to min(bandwidth, compute) bound)",
         "Acceptance for demo: 1-13 tok/s fine (Jeff). 0.5B comfortably in range; 1.5B low end acceptable.",
         f"{'model':<14}{'NTILE':>6}{'DDR GB/s':>10}{'low':>8}{'mid':>8}{'high':>8}  bound"]
    for model,ntile,ddr,lo,mid,hi,bound in table():
        out.append(f"{model:<14}{ntile:>6}{ddr:>10.0f}{lo:>8.1f}{mid:>8.1f}{hi:>8.1f}  {bound}")
    return "\n".join(out)
