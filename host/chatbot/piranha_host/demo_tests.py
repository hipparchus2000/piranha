"""Demo prompt runner: tok/s, TTFT, greedy match vs host reference.

Works against simulator backend now; same runner shape for USB
backend later on the actual Tang (Jeff narrates live demo then).
Timing here is host wall-clock of the simulator, NOT hardware tok/s.
Hardware estimates live in perf.py (acceptance 1-13 tok/s for demo).
"""
from __future__ import annotations
import time
from .simulator import decode_demo

DEMO_PROMPTS=[
 {"id":"hello","prompt":"Hello, who are you?","tokens":16},
 {"id":"capital","prompt":"What is the capital of Wales?","tokens":16},
 {"id":"count","prompt":"Count from one to ten.","tokens":24},
 {"id":"piranha","prompt":"Explain what an inference chip does in one sentence.","tokens":32},
 {"id":"poem","prompt":"Write a two-line poem about the sea at Aberystwyth.","tokens":32},
]

def _prompt_tokens(text):
    return [t%64 for t in text.encode("utf-8")][:16] or [1]

def run_prompt(backend,prompt,n_tokens=16):
    """Run one prompt; record TTFT, tok/s, greedy match vs host."""
    ptoks=_prompt_tokens(prompt)
    t0=time.perf_counter()
    # TTFT: time to first generated token (generate 1, then rest)
    first=backend.generate(ptoks,n=1)
    ttft=time.perf_counter()-t0
    rest=backend.generate(ptoks,n=n_tokens)[1:] if n_tokens>1 else []
    total=time.perf_counter()-t0
    generated=(first+rest)[:n_tokens]
    host=decode_demo(n_tokens=n_tokens,prompt=tuple(ptoks))["generated"]
    match=sum(1 for a,b in zip(generated,host) if a==b)
    return {"prompt":prompt,"prompt_tokens":ptoks,"generated":generated,
            "host_greedy":host,"greedy_match":f"{match}/{len(host)}",
            "greedy_match_frac":match/max(1,len(host)),
            "ttft_s":round(ttft,4),
            "tok_s_wall":round(len(generated)/total,2) if total>0 else None,
            "total_s":round(total,4),
            "note":"simulator wall-clock, not hardware tok/s"}

def run_demo_tests(backend,prompts=None):
    results=[run_prompt(backend,p["prompt"],p.get("tokens",16))
             for p in (prompts or DEMO_PROMPTS)]
    return {"backend":getattr(backend,"name","unknown"),
            "acceptance_tok_s":"1-13 fine for demonstration (Jeff)",
            "results":results}

def format_results(report):
    out=[f"backend={report['backend']}  acceptance: {report['acceptance_tok_s']}",
         f"{'prompt':<52}{'TTFT s':>8}{'tok/s*':>9}{'greedy':>9}"]
    for r in report["results"]:
        out.append(f"{r['prompt'][:50]:<52}{r['ttft_s']:>8}{r['tok_s_wall']:>9}"
                   f"{r['greedy_match']:>9}")
    out.append("* simulator wall-clock tok/s, not hardware. Hardware estimate: --perf")
    return "\n".join(out)
