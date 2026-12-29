
"""Chatbot CLI: simulator backend now, USB stub for later.

Windows:  py -m piranha_host.cli --demo
          py -m piranha_host.cli --perf
          py -m piranha_host.cli --gguf model.gguf --inspect
          py -m piranha_host.cli --chat
"""
from __future__ import annotations
import argparse, json, sys
from .backend import SimulatorBackend, USBBackend
from .perf import format_table
from .simulator import decode_demo

def byte_tokenize(text): return list(text.encode("utf-8"))[:64] or [1]
def byte_detokenize(tokens):
    return bytes(t%256 for t in tokens).decode("utf-8","replace")

def main(argv=None):
    ap=argparse.ArgumentParser(prog="piranha-host")
    ap.add_argument("--demo",action="store_true",help="synthetic end-to-end decode")
    ap.add_argument("--perf",action="store_true",help="tokens/sec estimates table")
    ap.add_argument("--gguf",help="path to GGUF (inspect only, no download)")
    ap.add_argument("--inspect",action="store_true")
    ap.add_argument("--chat",action="store_true")
    ap.add_argument("--demo-tests",action="store_true",help="run DEMO-TESTS.md prompts, record tok/s TTFT greedy match")
    ap.add_argument("--backend",choices=["simulator","usb"],default="simulator")
    ap.add_argument("--port",help="COM port for USB stub, e.g. COM5")
    ap.add_argument("--tokens",type=int,default=16)
    ap.add_argument("--serve",action="store_true",help="HTTP API server (programmatic use)")
    ap.add_argument("--serve-host",default="127.0.0.1")
    ap.add_argument("--serve-port",type=int,default=8765)
    args=ap.parse_args(argv)
    if args.perf:
        print(format_table()); return 0
    if args.gguf and args.inspect:
        from .gguf import load_gguf
        from .quant import conversion_plan
        g=load_gguf(args.gguf)
        print(json.dumps(g.qwen_config(),indent=1,default=str))
        print(f"tensors={len(g.tensors)} data_offset={g.data_offset}")
        plan=conversion_plan(g)
        print(f"resident plan total={plan['total_bytes']/1e6:.1f} MB "
              f"fits_1gb={plan['fits_1gb']}")
        return 0
    if args.demo_tests:
        from .demo_tests import run_demo_tests, format_results
        backend=SimulatorBackend() if args.backend=="simulator" else USBBackend(args.port)
        print(format_results(run_demo_tests(backend))); return 0
    if args.demo:
        r=decode_demo(n_tokens=args.tokens)
        print("synthetic decode demo (tiny model, descriptor programs)")
        print(json.dumps(r,indent=1)); return 0
    backend=SimulatorBackend() if args.backend=="simulator" else USBBackend(args.port)
    if args.serve:
        from .server import serve
        return serve(backend,host=args.serve_host,port=args.serve_port)
    print(f"Piranha chatbot prototype, backend={backend.name}")
    print("Type a prompt, Ctrl-C to exit. Simulator uses a tiny synthetic model;")
    print("output tokens are demonstrator gibberish, not Qwen quality.")
    try:
        while True:
            line=input("> ").strip()
            if not line: continue
            toks=backend.generate([t%64 for t in byte_tokenize(line)],n=args.tokens)
            print(toks, repr(byte_detokenize(toks)))
    except (KeyboardInterrupt,EOFError):
        print()
    return 0
if __name__=="__main__":
    sys.exit(main())
