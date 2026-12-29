# Piranha GGUF -> SD tool, 29 Dec 2026

Raw-sector SD format v1 (no FAT, Jeff's choice): PIR1-compatible
header for the existing boot_dma standalone loader, PIRW container
in the weights region it copies to DDR. Converter + verifier +
boot simulator + card writer, one stdlib-only Python file, Windows
and Pi. See README.md / SD-FORMAT.md.

Evidence (this VM, 29 Dec 2026):
- 10/10 unit tests pass (codecs, synthetic GGUF end-to-end,
  corruption detection, writer refusals, CLI), warnings as errors.
- Real model: SmolLM2-135M-Instruct Q8_0 GGUF (139 MB, 272 tensors,
  134.5M params) -> 70 MB image (142,322 sectors) in 2m13s.
  FP4 round-trip vs source: cosine 0.9948, rel. Frobenius 0.102,
  RMSE 0.0185. Independent verify --gguf reproduced the same
  numbers exactly; all tensor CRCs ok; 49,152 tokenizer tokens
  carried in the container.
- Simulation only: no card booted on hardware (SD CS pin
  unconfirmed, DDR3 IP unbound). Nothing programmed.
