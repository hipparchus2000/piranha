# Piranha SD format v1 — raw sectors, no filesystem

Jeff, 29 Dec 2026: raw sector format, no FAT initially. The writer
writes the image sequentially from sector 0 at a fixed offset; the
board reads fixed sector offsets. Nothing to mount, parse or patch.

## Alignment with the existing standalone loader

Sector 0's first 24 bytes are **byte-identical** to the header
`poc/rtl/boot_dma.v` already parses (magic `PIR1`), and the region
order is exactly its fixed boot script:

```
sector 0                     header (below)
sector 1 .. 1+W-1            weights region  -> DDR address 0
sector 1+W .. 1+W+3          font, 4 sectors = 2048 B (128 glyphs 8x16)
sector 1+W+4                 token table, 256 B used (byte -> display)
```

`boot_dma.v` copies the weights region to DDR as an opaque blob, so
the self-describing container lives *inside* that region: current
RTL loads it unchanged, and the future layer sequencer / cluster
controller reads the directory from DDR. The host-side `SD_LOAD`
opcode (board_ctrl.v: `[lba32][blocks16][ddr_addr32]`) can also load
any region by LBA for bring-up/debug; sector numbers here are LBAs.

All integers little-endian. Sector = 512 bytes everywhere.

## Sector 0 header

Bytes 0..23 — existing PIR1 header, unchanged:

| offset | field | notes |
|---|---|---|
| 0..3 | `"PIR1"` | boot_dma magic check |
| 4..7 | weights_sector u32 | always 1 in v1 |
| 8..11 | weights_sectors u32 | W, ceil(container_bytes/512) |
| 12..15 | font_sector u32 | 1+W |
| 16..19 | tokentab_sector u32 | 1+W+4 |
| 20 | model_id u8 | caller's choice, default 1 |
| 21 | eos_token u8 | byte-token models only; 0 here (real EOS is u32 at 56) |
| 22..23 | context_len u16 | capped at 65535; full value in config JSON |

Bytes 24..511 — v1 extension (ignored by current boot_dma):

| offset | field |
|---|---|
| 24..25 | format_version u16 = 1 |
| 26..27 | header_bytes u16 = 512 |
| 28..31 | flags u32 = 0 |
| 32..39 | weights_bytes_exact u64 (container size, unpadded) |
| 40..43 | container_crc32 u32 (zlib CRC32 of container bytes) |
| 44..47 | image_sectors u32 = tokentab_sector+1 |
| 48..51 | ddr_base u32 = 0 |
| 52..55 | ddr_capacity u32 (default 1 GiB, Tang Mega 138K Dock) |
| 56..59 | eos_token_id u32 |
| 60..63 | bos_token_id u32 |
| 64..127 | model name, UTF-8, NUL-padded, max 63 bytes |
| 128..159 | source GGUF SHA-256 |
| 160..511 | zero |

## Weights container (`PIRW`, at DDR base)

Header, 72 bytes used, padded to 128:

```
0..3 "PIRW"   4..5 version u16=1   6..7 header_bytes u16=128
8..11 tensor_count u32
12..19 dir_offset u64      20..27 dir_bytes u64
28..35 config_offset u64   36..43 config_bytes u64
44..51 tokenizer_offset u64  52..59 tokenizer_bytes u64
60..67 total_bytes u64     68..69 group u16=32
70..71 flags u16=0         72..75 reserved u32=0   76..127 zero
```

Then, each 32-byte aligned (one 256-bit DDR beat, matching the
`ddr_adapter` contract): directory, config JSON (GGUF metadata minus
tokenizer), tokenizer JSON (tokens/merges/bos/eos/template as in the
GGUF), then per tensor: data, then scales. Offsets are from the
container start = DDR base, so a directory entry's `data_offset` is
its DDR address.

Directory entry (variable length, name last):

```
name_len u16, kind u8, ndims u8, dims 4*u32 (ggml order),
rows u32, cols u32, data_offset u64, data_bytes u64,
scales_offset u64, scales_bytes u64, crc32 u32 (data+scales),
group u16, reserved u16, name bytes (UTF-8, no NUL)
```

Kinds:

- **1 = FP4 matrix.** Rows = output dim, cols = input dim (ggml
  `dims[1]`, `dims[0]`). Per row, groups of 32 consecutive columns;
  one FP8 E4M3 scale byte per group in the scales array (row-major,
  `rows * ceil(cols/32)` bytes); weights packed two per byte, low
  nibble = even column. FP4 is E2M1: sign bit + magnitude index into
  `0, 0.5, 1, 1.5, 2, 3, 4, 6`; value = code_value × scale. Scale =
  max|w| in group / 6, rounded to nearest E4M3 (ties to even code);
  an all-zero group has scale 0. This is the repo format
  (`variants/local/model/qwen25.py` QuantSpec FP4_G32, codec in
  `fp4_quality.py`). Note: the chatbot host quantiser
  (`host/chatbot/piranha_host/quant.py`) uses FP16 scales instead —
  that inconsistency predates this format; v1 follows the model
  spec (FP8, 0.53125 bytes/weight). Flagged for Jeff to settle.
- **2 = FP16 vector.** Norms/biases, `rows` IEEE half values, no
  scales. (Source F32 norms are rounded to FP16; error is reported
  in verification.)

## What the converter accepts / refuses

GGUF v2/v3; tensor types F32, F16, BF16, Q4_0, Q5_0, Q8_0, Q4_K,
Q6_K (dequantised, then requantised to FP4 — error vs the *source
file's* weights is measured and printed; a Q4_K_M source already
carries its own quantisation error, so this is not error vs the
original checkpoint and no perplexity claim follows). Matrices and
vectors only; anything else, an unsupported type, or a container
larger than the DDR capacity is refused with a message, never
silently truncated.

## Honest limits

- Simulation only so far: `simulate` mirrors `boot_dma.v` sector by
  sector in Python; no card has been booted on hardware (SD CS pin
  still unconfirmed, DDR3 IP not yet bound — see
  `docs/DDR3-SD-PREP.md`). Nothing programmed.
- The on-board token table is the PoC's 256-byte byte table. The full
  BPE tokenizer travels in the container for the host / future FSM,
  but no BPE merge loop exists in RTL yet, by the PoC's design.
- The default font is the PoC placeholder glyph set; pass
  `--font file` (2048 bytes) for a real 8x16 font.
- Conversion is pure Python, ~1M weights/second on this VM:
  SmolLM2-135M took 2m13s; a 0.5B model is roughly 8 minutes, a Pi
  will be slower. Convert on the PC, write the card anywhere.
