# Piranha host prototype + simulator harness

> **Downloads (29 Dec 2026):** Windows zip and Raspberry Pi tar.gz are
> attached to the GitHub Release `piranha-chatbot-2026-12-29` on
> https://github.com/hipparchus2000/piranha/releases - see
> `START-HERE-WINDOWS.txt` / `START-HERE-PI.txt` in this folder.
> Both are the same Python 3.10+ standard-library code with platform
> launchers. **Simulator only: tiny synthetic model, gibberish output,
> no Qwen model included, USB/FPGA path untested.** Pi package tested
> on Linux x86_64, not yet on physical Pi hardware.

Host-side demonstrator for Piranha inference silicon: a Windows PC
chatbot connected by USB to a Tang Mega 138K, Qwen GGUF weights
resident in the Tang's 1 GB DDR3, Piranha tiles running decode.
USB carries descriptors and tokens only — weights are loaded once
and stay resident, which is why USB bandwidth is enough.

**Status: prototype + simulator. No hardware claims.** Board not
arrived, nothing programmed, DDR3/USB3 paths unproven (blockers
below). Simulator output is a tiny synthetic model, not Qwen quality.

## Acceptance range

**1–13 tokens/sec is fine for a demonstration** (Jeff, 26 Dec 2026).
Qwen2.5-0.5B target sits comfortably in range; Qwen2.5-1.5B at the
low end is acceptable for a demo. No over-optimisation beyond that
for v1.

## Run on Windows

Python 3.10+, standard library only (USB serial later needs the
optional `pyserial`: `pip install pyserial`).

```
cd piranha-host
py -m unittest discover -s tests
py -m piranha_host.cli --demo
py -m piranha_host.cli --demo-tests
py -m piranha_host.cli --perf
py -m piranha_host.cli --gguf qwen2.5-0.5b-q4_k_m.gguf --inspect
py -m piranha_host.cli --chat
```

`--inspect` parses GGUF header/metadata/tensor directory, extracts
Qwen2.5 config, and prints the resident-weight conversion plan
(addresses/sizes in Tang DDR3, fits-1GB check). It does not load or
download a model. `--demo-tests` runs the DEMO-TESTS.md prompts and
records TTFT, tok/s and greedy match vs host reference.

## Run on Raspberry Pi

Python 3.10+, standard library only, no compiled binaries:

```
tar xzf piranha-chatbot-pi-2026-12-29.tar.gz
cd piranha-chatbot-pi
./demo-pi.sh
./chat-pi.sh
python3 -m unittest discover -s tests
```

Tested on Linux x86_64; not yet tested on physical Pi hardware.

## Architecture

```mermaid
flowchart LR
  PC[Windows PC chatbot<br/>tokenizer, sampling, CLI] -->|USB frames<br/>descriptors + tokens| TANG[Tang Mega 138K]
  GGUF[Qwen GGUF Q4_K_M] -->|convert once<br/>FP4 block scales| PC
  PC -->|load weights once| DDR[(Tang 1 GB DDR3<br/>resident weights + KV)]
  TANG --> DDR
  TANG --> TILES[Piranha tiles<br/>MAC + SRAM + sequencer]
  TILES -->|logits / token| PC
```

Text version: PC owns chat/tokenizer/sampling and converts GGUF
Q4_K_M tensors to Piranha FP4 (E2M1, group-32 FP16 scales) once.
Converted weights load over USB into Tang DDR3 and stay resident.
Per decode step the PC sends a descriptor program (256-bit
descriptors, format exactly as piranha repo
`docs/DESCRIPTOR-ISA.md`); tiles stream weights from DDR3, KV cache
stays on the Tang, and a token/logits come back.

## Modules

| file | what |
|---|---|
| `piranha_host/gguf.py` | GGUF v2/v3 header, metadata, tensor directory, Qwen config |
| `piranha_host/quant.py` | Q4_K dequant, FP4 group-32 quantise, conversion/address plan |
| `piranha_host/descriptor.py` | 256-bit descriptor encode/decode/validate, layer + decode program builders |
| `piranha_host/simulator.py` | golden ops (matvec, RMSNorm, RoPE, SiLU/SwiGLU, softmax, KV attention), descriptor executor, synthetic decode |
| `piranha_host/perf.py` | cycle/bandwidth tokens/sec estimates |
| `piranha_host/protocol.py` | wire framing `[0xA5][ver][op][len16][payload][crc32]`, aligned with board RTL/host client in piranha repo |
| `piranha_host/backend.py` | `SimulatorBackend` now; `USBBackend` stub, **untested on hardware** |
| `piranha_host/demo_tests.py` | DEMO-TESTS.md prompt runner: TTFT, tok/s, greedy match |
| `piranha_host/cli.py` | chatbot CLI, `--demo/--demo-tests/--perf/--inspect/--chat` |
| `DEMO-TESTS.md` | demo prompts, measurement sheet, narration beats |
| `tests/test_all.py` | 20 unit tests, synthetic tensors/GGUF only, no model download |

Layer program order mirrors `piranha_layer_seq.v`: CFG kv_base →
RMSNorm → DMA_A → Q,K,V (per-tile DMA_W + RUN) → RoPE → KV-append →
attention → O → residual → RMSNorm → gate,up → SwiGLU → down →
residual → REDUCE → BARRIER.

## Tokens/sec estimates (labelled estimates, not measurements)

Basis: measured stage-1 Fmax 48.048 MHz (NTILE=8, under 50 MHz
constraint, not clean closure), 16 FP4 MACs/cycle/tile, 0.53
bytes/weight (FP4 + scales), decode reads all weights per token,
efficiency 0.40/0.55/0.70 applied to min(bandwidth, compute) bound.

| model | NTILE | DDR GB/s | low | mid | high | bound |
|---|---:|---:|---:|---:|---:|---|
| Qwen2.5-0.5B | 8 | 2 | 3.1 | 4.2 | 5.3 | bandwidth |
| Qwen2.5-0.5B | 8 | 4 | 5.0 | 6.8 | 8.7 | compute |
| Qwen2.5-0.5B | 8 | 6 | 5.0 | 6.8 | 8.7 | compute |
| Qwen2.5-0.5B | 16 | 2 | 3.1 | 4.2 | 5.3 | bandwidth |
| Qwen2.5-0.5B | 16 | 4 | 6.1 | 8.4 | 10.7 | bandwidth |
| Qwen2.5-0.5B | 16 | 6 | 9.2 | 12.6 | 16.0 | bandwidth |
| Qwen2.5-1.5B | 8 | 2 | 1.0 | 1.3 | 1.7 | bandwidth |
| Qwen2.5-1.5B | 8 | 4 | 1.6 | 2.2 | 2.8 | compute |
| Qwen2.5-1.5B | 8 | 6 | 1.6 | 2.2 | 2.8 | compute |
| Qwen2.5-1.5B | 16 | 2 | 1.0 | 1.3 | 1.7 | bandwidth |
| Qwen2.5-1.5B | 16 | 4 | 2.0 | 2.7 | 3.4 | bandwidth |
| Qwen2.5-1.5B | 16 | 6 | 2.9 | 4.0 | 5.1 | bandwidth |

Reading against acceptance: 0.5B mid estimates 4.2–12.6 tok/s sit
comfortably in the 1–13 demo range; 1.5B at 1.3–4.0 tok/s is the
acceptable low end. NTILE=16 helps only where bandwidth allows.
Prefill, KV re-reads at long context, and host overhead will pull
real numbers down; measure on hardware, then replace this table.

## Honest blockers

1. **Board**: Tang Mega 138K not arrived; device version B/C unknown
   until FPGA marking is read. Nothing programmed.
2. **Timing**: 48.048 MHz is measured Fmax under a 50 MHz constraint
   with violated endpoints; bitstream still 50 MHz-clocked. PLL
   derate + clean rerun before programming.
3. **DDR3**: controller/IP not bound or proven; stage-1 uses 32 KiB
   SRAM stand-in, DDR/SD tied off. Resident-weight plan assumes
   working 1 GB DDR3 at 2–6 GB/s sustained — estimate, unmeasured.
4. **USB**: framing matches existing board protocol, but USB3 device
   stack and end-to-end load/descriptor/token path are untested on
   hardware. `USBBackend` is a stub; generate raises until proven.
5. **Quantisation quality**: FP4 conversion validated on synthetic
   tensors only. Qwen FP4 vs Q4_K_M perplexity/output validation
   still owed before quality claims.
6. **Full transformer on tiles**: ops and layer sequencing exist in
   RTL/golden; end-to-end Qwen layer vs host reference on hardware
   is the gate. Tile accumulators not yet routed into vector
   scratch in the current slice (activations cross via host/DMA_A).
7. **Tokenizer**: CLI uses byte fallback; real Qwen BPE from GGUF
   tokenizer metadata is a later slice.

## Next steps

Board arrival → identify B/C → PLL derate clean rerun → program →
DDR3 bring-up and bandwidth measurement → USB load of converted
0.5B weights → one layer vs host → full decode → DEMO-TESTS.md
live sheet with Jeff narrating.
