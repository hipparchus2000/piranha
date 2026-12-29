# Piranha GGUF -> SD card tool

Turns a GGUF model into a raw-sector SD image the Piranha standalone
loader (`boot_dma.v`, PIR1 header) can boot: FP4 E2M1 group-32
weights with FP8 scales in DDR, font + token table sectors, config
and tokenizer in the container. No FAT, no filesystem — fixed sector
offsets, written sequentially from sector 0. Format: `SD-FORMAT.md`.

Stdlib-only Python 3.9+; same tool on Windows and Raspberry Pi.

## Quick start

Windows (Command Prompt / PowerShell, Python from python.org):

```
py tool\piranha_sd.py convert model.gguf model.img --progress
py tool\piranha_sd.py verify model.img --gguf model.gguf
py tool\piranha_sd.py write-card model.img \\.\PhysicalDrive2 --yes-erase-card
```

Pi / Linux:

```
python3 tool/piranha_sd.py convert model.gguf model.img --progress
python3 tool/piranha_sd.py verify model.img --gguf model.gguf
lsblk                      # find the card, e.g. /dev/sdb -- check size!
sudo python3 tool/piranha_sd.py write-card model.img /dev/sdb --yes-erase-card
```

**write-card erases the card from sector 0. There is no undo.**
Check the device number/size twice; the tool refuses without
`--yes-erase-card`, refuses mounted devices on Linux, verifies the
image before writing, and reads the card back byte-for-byte after.

## Commands

| command | what |
|---|---|
| `convert in.gguf out.img` | GGUF -> image; prints sizes + FP4 error vs source. Options: `--name`, `--model-id`, `--context`, `--font file`, `--ddr-mib` (default 1024), `--progress` |
| `verify out.img [--gguf in.gguf]` | boot simulation + all CRCs; with `--gguf`, full dequantised round-trip error per tensor |
| `simulate out.img` | mirror `boot_dma.v`: sectors -> DDR/font/token table, report what the board would hold |
| `inspect out.img` | header, config, tensor directory with DDR offsets |
| `write-card out.img DEVICE --yes-erase-card` | raw write + read-back verify (see warning above) |

Supported GGUF tensor types: F32, F16, BF16, Q4_0, Q5_0, Q8_0,
Q4_K, Q6_K. Matrices -> FP4 g32, vectors (norms/biases) -> FP16.
Anything unsupported, or a model that does not fit the DDR capacity,
is refused loudly.

Speed: pure Python, ~1M weights/s on a desktop VM (SmolLM2-135M:
2m13s convert, 1m27s full verify). Convert on the PC; the Pi is fine
for verify/write.

## Tests

```
python3 -m unittest discover -s tests -v     # py -m unittest on Windows
```

10 tests: FP4/FP8 codecs (all codes, ties), synthetic GGUF
(F32/Q8_0/Q4_K/F16 + tokenizer) convert -> verify -> round-trip,
PIR1 header vs boot_dma layout, corruption/truncation detection,
DDR-capacity refusal, card writer to a file + refusal paths, CLI.

## Status / honest limits

Simulation-verified only; no card booted on hardware yet (SD CS pin
unconfirmed, DDR3 IP unbound — `docs/DDR3-SD-PREP.md` in the piranha
repo). Default font is the PoC placeholder. Full BPE tokenizer is
stored in the container but no BPE loop exists in RTL yet. One open
inconsistency flagged in SD-FORMAT.md: FP8 scales here (model spec)
vs FP16 scales in the chatbot host quantiser.
