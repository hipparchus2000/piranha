#!/usr/bin/env python3
"""Piranha GGUF -> raw SD image converter, verifier, card writer.

Stdlib only; runs on Windows (py launcher) and Raspberry Pi / Linux
(python3). See SD-FORMAT.md for the on-card format. In short: sector 0
is byte-compatible with the existing standalone loader
(poc/rtl/boot_dma.v, magic "PIR1"); the weights region it copies to
DDR address 0 is a self-describing "PIRW" container holding FP4
E2M1 / group-32 / FP8-E4M3-scale matrices, FP16 vectors, the model
config and the tokenizer, each CRC32-checked.
"""
from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import math
import os
import struct
import sys
import zlib
from dataclasses import dataclass, field

SECTOR = 512
GROUP = 32
DDR_ALIGN = 32            # one 256-bit DDR beat (ddr_adapter contract)
DEFAULT_DDR_BYTES = 1 << 30   # Tang Mega 138K Dock: 1 GiB DDR3
FORMAT_VERSION = 1

# ---------------------------------------------------------------- GGUF
GGML_F32, GGML_F16, GGML_Q4_0, GGML_Q5_0, GGML_Q8_0 = 0, 1, 2, 6, 8
GGML_Q4_K, GGML_Q6_K, GGML_BF16 = 12, 14, 30
TYPE_NAMES = {0: "F32", 1: "F16", 2: "Q4_0", 6: "Q5_0", 8: "Q8_0",
              12: "Q4_K", 14: "Q6_K", 30: "BF16"}
_BLOCK = {GGML_F32: (1, 4), GGML_F16: (1, 2), GGML_BF16: (1, 2),
          GGML_Q4_0: (32, 18), GGML_Q5_0: (32, 22), GGML_Q8_0: (32, 34),
          GGML_Q4_K: (256, 144), GGML_Q6_K: (256, 210)}
_KV_SCALAR = {0: ("B", 1), 1: ("b", 1), 2: ("H", 2), 3: ("h", 2),
              4: ("I", 4), 5: ("i", 4), 6: ("f", 4), 7: ("?", 1),
              10: ("Q", 8), 11: ("q", 8), 12: ("d", 8)}


@dataclass(frozen=True)
class TensorInfo:
    name: str
    dims: tuple          # ggml order: dims[0] = contiguous (in) dim
    type_id: int
    offset: int          # relative to GGUF data start

    @property
    def type_name(self):
        return TYPE_NAMES.get(self.type_id, f"type{self.type_id}")

    @property
    def n_elements(self):
        n = 1
        for d in self.dims:
            n *= d
        return n

    @property
    def n_bytes(self):
        if self.type_id not in _BLOCK:
            raise ValueError(f"unsupported ggml type {self.type_id} "
                             f"({self.type_name}) for tensor {self.name}; "
                             f"supported: {sorted(TYPE_NAMES.values())}")
        per_w, per_b = _BLOCK[self.type_id]
        if self.n_elements % per_w:
            raise ValueError(f"tensor {self.name}: {self.n_elements} "
                             f"elements not a multiple of block {per_w}")
        return self.n_elements // per_w * per_b

    @property
    def rows_cols(self):
        if len(self.dims) != 2:
            raise ValueError(f"tensor {self.name} is {len(self.dims)}-D")
        return self.dims[1], self.dims[0]     # rows=out, cols=in


class GGUFFile:
    """Header/metadata/tensor directory; tensor bytes read on demand."""

    def __init__(self, path):
        self.path = str(path)
        self._f = open(path, "rb")
        try:
            self._parse()
        except Exception:
            self._f.close()
            raise

    def close(self):
        self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _read(self, n):
        data = self._f.read(n)
        if len(data) != n:
            raise ValueError(f"truncated GGUF at {self._f.tell()}")
        return data

    def _str(self):
        (n,) = struct.unpack("<Q", self._read(8))
        if n > 1 << 26:
            raise ValueError(f"implausible GGUF string length {n}")
        return self._read(n).decode("utf-8")

    def _value(self, t):
        if t == 8:
            return self._str()
        if t == 9:
            et, n = struct.unpack("<IQ", self._read(12))
            if n > 1 << 24:
                raise ValueError(f"implausible GGUF array length {n}")
            if et == 8:
                return [self._str() for _ in range(n)]
            if et not in _KV_SCALAR:
                raise ValueError(f"unsupported GGUF array elem type {et}")
            fmt, sz = _KV_SCALAR[et]
            return list(struct.unpack(f"<{n}{fmt}", self._read(n * sz)))
        if t not in _KV_SCALAR:
            raise ValueError(f"unsupported GGUF kv type {t}")
        fmt, sz = _KV_SCALAR[t]
        return struct.unpack("<" + fmt, self._read(sz))[0]

    def _parse(self):
        magic = self._read(4)
        if magic != b"GGUF":
            raise ValueError(f"not a GGUF file (magic {magic!r})")
        self.version, n_tensors, n_kv = struct.unpack("<IQQ", self._read(20))
        if self.version not in (2, 3):
            raise ValueError(f"unsupported GGUF version {self.version}")
        if n_tensors > 100000 or n_kv > 100000:
            raise ValueError("implausible GGUF tensor/kv count")
        self.metadata = {}
        for _ in range(n_kv):
            key = self._str()
            (t,) = struct.unpack("<I", self._read(4))
            self.metadata[key] = self._value(t)
        self.tensors = {}
        for _ in range(n_tensors):
            name = self._str()
            (nd,) = struct.unpack("<I", self._read(4))
            if nd > 4:
                raise ValueError(f"tensor {name}: {nd} dims")
            dims = struct.unpack(f"<{nd}Q", self._read(8 * nd))
            type_id, offset = struct.unpack("<IQ", self._read(12))
            if name in self.tensors:
                raise ValueError(f"duplicate tensor {name}")
            self.tensors[name] = TensorInfo(name, tuple(dims), type_id, offset)
        alignment = self.metadata.get("general.alignment", 32)
        pos = self._f.tell()
        self.data_start = -(-pos // alignment) * alignment

    def tensor_bytes(self, name):
        info = self.tensors[name]
        self._f.seek(self.data_start + info.offset)
        return self._read(info.n_bytes)

    def dequantize(self, name):
        info = self.tensors[name]
        return dequantize_block(info.type_id, self.tensor_bytes(name),
                                info.n_elements)

    def dequantize_rows(self, name, rows):
        """Selected matrix rows; row = dims[1] slice, cols = dims[0]."""
        info = self.tensors[name]
        n_rows, cols = info.rows_cols
        per_w, per_b = _BLOCK[info.type_id]
        if cols % per_w:
            raise ValueError(f"{name}: cols {cols} not block-aligned")
        row_bytes = cols // per_w * per_b
        out = []
        for r in rows:
            if not 0 <= r < n_rows:
                raise ValueError(f"row {r} outside [0, {n_rows})")
            self._f.seek(self.data_start + info.offset + r * row_bytes)
            out.append(dequantize_block(info.type_id,
                                        self._read(row_bytes), cols))
        return out


def _f16(b):
    return struct.unpack("<e", b)[0]


def _scale_min_k4(j, scales):
    if j < 4:
        return scales[j] & 63, scales[j + 4] & 63
    return ((scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4),
            (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4))


def dequantize_block(type_id, data, n):
    if type_id == GGML_F32:
        return list(struct.unpack(f"<{n}f", data[:4 * n]))
    if type_id == GGML_F16:
        return list(struct.unpack(f"<{n}e", data[:2 * n]))
    if type_id == GGML_BF16:
        return [struct.unpack("<f", struct.pack("<I", v << 16))[0]
                for v in struct.unpack(f"<{n}H", data[:2 * n])]
    if type_id not in _BLOCK:
        raise ValueError(f"unsupported ggml type {type_id}")
    per_w, per_b = _BLOCK[type_id]
    if n % per_w or len(data) < n // per_w * per_b:
        raise ValueError("block data length mismatch")
    out = []
    for off in range(0, n // per_w * per_b, per_b):
        blk = data[off:off + per_b]
        if type_id == GGML_Q8_0:
            d = _f16(blk[0:2])
            out.extend(d * q for q in struct.unpack("<32b", blk[2:34]))
        elif type_id == GGML_Q4_0:
            d = _f16(blk[0:2])
            qs = blk[2:18]
            out.extend(d * ((qs[j] & 0x0F) - 8) for j in range(16))
            out.extend(d * ((qs[j] >> 4) - 8) for j in range(16))
        elif type_id == GGML_Q5_0:
            d = _f16(blk[0:2])
            (qh,) = struct.unpack("<I", blk[2:6])
            qs = blk[6:22]
            vals = [0] * 32
            for j in range(16):
                vals[j] = (qs[j] & 0x0F) | (((qh >> j) & 1) << 4)
                vals[j + 16] = (qs[j] >> 4) | (((qh >> (j + 16)) & 1) << 4)
            out.extend(d * (q - 16) for q in vals)
        elif type_id == GGML_Q4_K:
            d, dmin = _f16(blk[0:2]), _f16(blk[2:4])
            scales, qs = blk[4:16], blk[16:144]
            vals = [0.0] * 256
            for chunk in range(4):
                for half in range(2):
                    j = chunk * 2 + half
                    sc, mn = _scale_min_k4(j, scales)
                    for i in range(32):
                        byte = qs[chunk * 32 + i]
                        q = (byte & 0x0F) if half == 0 else (byte >> 4)
                        vals[j * 32 + i] = d * sc * q - dmin * mn
            out.extend(vals)
        elif type_id == GGML_Q6_K:
            ql, qh, scales = blk[0:128], blk[128:192], blk[192:208]
            d = _f16(blk[208:210])
            vals = [0.0] * 256
            for half in range(2):
                for i in range(32):
                    for part in range(4):
                        if part == 0:
                            q = (ql[half * 64 + i] & 0x0F) | \
                                (((qh[half * 32 + i] >> 0) & 3) << 4)
                            idx = half * 128 + i
                        elif part == 1:
                            q = (ql[half * 64 + i + 32] & 0x0F) | \
                                (((qh[half * 32 + i] >> 2) & 3) << 4)
                            idx = half * 128 + i + 32
                        elif part == 2:
                            q = (ql[half * 64 + i] >> 4) | \
                                (((qh[half * 32 + i] >> 4) & 3) << 4)
                            idx = half * 128 + i + 64
                        else:
                            q = (ql[half * 64 + i + 32] >> 4) | \
                                (((qh[half * 32 + i] >> 6) & 3) << 4)
                            idx = half * 128 + i + 96
                        sc = struct.unpack(
                            "<b", scales[idx // 16:idx // 16 + 1])[0]
                        vals[idx] = d * sc * (q - 32)
            out.extend(vals)
    return out

# ------------------------------------------------- Piranha FP4 / FP8
FP4_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
# Midpoints between adjacent magnitudes; ties go to the even index,
# matching variants/local/model/fp4_quality.py fp4_encode.
_FP4_THRESH = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)


def fp4_decode(code):
    v = FP4_VALUES[code & 0x7]
    return -v if code & 0x8 else v


def fp4_encode(value):
    if math.isnan(value):
        raise ValueError("cannot encode NaN as FP4")
    a = abs(value)
    if a >= 6.0:
        mag = 7
    else:
        mag = bisect.bisect_right(_FP4_THRESH, a)
        # exact midpoint tie: prefer even magnitude index
        if mag > 0 and a == _FP4_THRESH[mag - 1] and (mag - 1) % 2 == 0:
            mag -= 1
    return (0x8 if value < 0 else 0) | mag


def fp8_e4m3_decode(code):
    """OCP E4M3: bias 7, subnormals at exp 0, NaN only S.1111.111."""
    sign = -1.0 if code & 0x80 else 1.0
    exp, man = (code >> 3) & 0xF, code & 0x7
    if exp == 15 and man == 7:
        return math.nan
    if exp == 0:
        return sign * (man / 8.0) * 2.0 ** -6
    return sign * (1.0 + man / 8.0) * 2.0 ** (exp - 7)


_FP8_POS = [fp8_e4m3_decode(c) for c in range(0x7F)]  # 0x7F is NaN
_FP8_MID = [(_FP8_POS[i] + _FP8_POS[i + 1]) / 2
            for i in range(len(_FP8_POS) - 1)]


def fp8_e4m3_encode(value):
    if math.isnan(value):
        raise ValueError("cannot encode NaN as FP8 scale")
    sign = 0x80 if value < 0 else 0
    a = min(abs(value), 448.0)
    code = bisect.bisect_right(_FP8_MID, a)
    if code > 0 and a == _FP8_MID[code - 1] and (code - 1) % 2 == 0:
        code -= 1
    return sign | code


def quantize_row_fp4(row):
    """One matrix row -> (packed bytes, FP8 scale bytes, stats tuple).
    Groups of 32 along the row (input dim); scale = max|w|/6 rounded
    to E4M3; low nibble = even column. Short final group zero-padded
    in the packed stream only up to a whole byte; scales still one
    per started group."""
    packed = bytearray()
    scales = bytearray()
    se = ref_sq = dot = q_sq = 0.0
    max_err = 0.0
    for gi in range(0, len(row), GROUP):
        g = row[gi:gi + GROUP]
        peak = max((abs(v) for v in g), default=0.0)
        if peak == 0.0:
            scales.append(0)
            packed.extend(b"\x00" * ((len(g) + 1) // 2))
            continue
        scode = fp8_e4m3_encode(peak / 6.0)
        scale = fp8_e4m3_decode(scode)
        scales.append(scode)
        if scale == 0.0:      # peak below smallest E4M3 subnormal/2
            packed.extend(b"\x00" * ((len(g) + 1) // 2))
            for v in g:
                se += v * v
                ref_sq += v * v
                max_err = max(max_err, abs(v))
            continue
        # Inlined fp4_encode/fp4_decode + stats: this loop runs once
        # per weight (135M+ for a small model), function calls dominate.
        codes = []
        inv = 1.0 / scale
        thresh = _FP4_THRESH
        vals = FP4_VALUES
        for v in g:
            x = v * inv
            a = -x if x < 0 else x
            if a >= 6.0:
                mag = 7
            elif a < 0.25:
                mag = 0
            elif a < 0.75:
                mag = 1
            elif a < 1.25:
                mag = 2
            elif a < 1.75:
                mag = 3
            elif a < 2.5:
                mag = 4
            elif a < 3.5:
                mag = 5
            elif a < 5.0:
                mag = 6
            else:
                mag = 7
            # exact midpoint ties -> even magnitude index
            if a in thresh and mag % 2 == 1:
                mag -= 1
            c = mag | (8 if x < 0 else 0)
            codes.append(c)
            q = vals[mag] * scale
            if x < 0:
                q = -q
            e = v - q
            se += e * e
            ref_sq += v * v
            dot += v * q
            q_sq += q * q
            ae = -e if e < 0 else e
            if ae > max_err:
                max_err = ae
        if len(codes) % 2:
            codes.append(0)
        packed.extend(codes[i] | (codes[i + 1] << 4)
                      for i in range(0, len(codes), 2))
    return bytes(packed), bytes(scales), (se, ref_sq, dot, q_sq, max_err)


def dequantize_row_fp4(packed, scales, cols):
    out = []
    per_group = GROUP // 2
    for gi, scode in enumerate(scales):
        scale = fp8_e4m3_decode(scode)
        take = min(GROUP, cols - gi * GROUP)
        base = gi * per_group
        for i in range(take):
            byte = packed[base + i // 2]
            code = (byte & 0x0F) if i % 2 == 0 else (byte >> 4)
            out.append(fp4_decode(code) * scale)
    return out

# ------------------------------------------------------- SD container
# Sector 0, first 24 bytes: exactly boot_dma.v's PIR1 header.
#   [0..3]"PIR1" [4..7]weights_sector [8..11]weights_sectors
#   [12..15]font_sector [16..19]tokentab_sector [20]model_id
#   [21]eos_token(byte models only; 0 here) [22..23]context_len
# Extension (ignored by current boot_dma, read by this tool / future RTL):
#   [24..25]format_version u16  [26..27]header_bytes u16 (=512)
#   [28..31]flags u32           [32..39]weights_bytes_exact u64
#   [40..43]container_crc32     [44..47]image_sectors u32
#   [48..51]ddr_base u32        [52..55]ddr_capacity u32
#   [56..59]eos_token_id u32    [60..63]bos_token_id u32
#   [64..127]model name utf8 NUL-padded
#   [128..159]source GGUF sha256   [160..511]zero
_HDR = struct.Struct("<4sIIIIBBH")
_EXT = struct.Struct("<HHIQIIIII I".replace(" ", ""))
# PIRW container header (at weights_sector, i.e. DDR base):
#   magic, version u16, header_bytes u16, tensor_count u32,
#   dir_offset u64, dir_bytes u64, config_offset u64, config_bytes u64,
#   tokenizer_offset u64, tokenizer_bytes u64, total_bytes u64,
#   group u16, flags u16, reserved u32        -> 72 bytes, padded to 128
_CONT = struct.Struct("<4sHHIQQQQQQQHHI")
CONT_HEADER_BYTES = 128
# Directory entry (variable; name follows):
#   name_len u16, kind u8 (1=FP4 matrix, 2=FP16 vector), ndims u8,
#   dims 4*u32 (ggml order), rows u32, cols u32,
#   data_offset u64, data_bytes u64, scales_offset u64, scales_bytes u64,
#   crc32 u32 (data+scales), group u16, reserved u16, name bytes
_DIR = struct.Struct("<HBBIIIIIIQQQQIHH")
KIND_FP4, KIND_FP16 = 1, 2


@dataclass
class DirEntry:
    name: str
    kind: int
    dims: tuple
    rows: int
    cols: int
    data_offset: int = 0
    data_bytes: int = 0
    scales_offset: int = 0
    scales_bytes: int = 0
    crc32: int = 0
    group: int = GROUP


@dataclass
class ConvertStats:
    tensors: int = 0
    params: int = 0
    fp4_params: int = 0
    se: float = 0.0
    ref_sq: float = 0.0
    dot: float = 0.0
    q_sq: float = 0.0
    max_err: float = 0.0
    per_tensor: list = field(default_factory=list)

    def summary(self):
        n = max(1, self.fp4_params)
        return {
            "tensors": self.tensors, "params": self.params,
            "fp4_params": self.fp4_params,
            "rmse_vs_source": math.sqrt(self.se / n),
            "max_abs_err": self.max_err,
            "rel_frobenius": math.sqrt(self.se / self.ref_sq)
            if self.ref_sq else 0.0,
            "cosine": self.dot / math.sqrt(self.ref_sq * self.q_sq)
            if self.ref_sq and self.q_sq else 1.0,
        }


def _align(n, a=DDR_ALIGN):
    return -(-n // a) * a


def placeholder_font():
    """Same placeholder glyphs as poc/tools/make_sd_image.py; replace
    with --font <2048-byte file> for a real 8x16 font."""
    out = bytearray()
    for ch in range(128):
        rows = [0xFF]
        for r in range(14):
            bit = (ch >> (r % 7)) & 1
            rows.append(0x81 | (0x3C if bit else 0x00)
                        | ((ch & 0x0F) << 2 if r % 3 == 0 else 0))
        rows.append(0xFF)
        out.extend(rows)
    return bytes(out)


def _jsonable(v):
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return str(v)
    return v


def build_container(gguf, progress=None):
    """GGUF -> (container bytes, ConvertStats). Matrices (2-D) become
    FP4 g32; vectors (1-D) stay FP16, per qwen25.QuantSpec. Anything
    else is refused loudly rather than silently mis-stored."""
    entries = []
    blobs = []          # (entry, data bytes, scales bytes)
    stats = ConvertStats()
    for name, info in gguf.tensors.items():
        if len(info.dims) == 2:
            rows, cols = info.rows_cols
            packed_all = bytearray()
            scales_all = bytearray()
            t_se = t_ref = t_dot = t_q = t_max = 0.0
            per_w = _BLOCK[info.type_id][0] if info.type_id in _BLOCK else 0
            if per_w and cols % per_w == 0:
                chunk = max(1, (1 << 20) // max(1, cols))
                for r0 in range(0, rows, chunk):
                    for row in gguf.dequantize_rows(
                            name, range(r0, min(rows, r0 + chunk))):
                        p, s, st = quantize_row_fp4(row)
                        packed_all += p
                        scales_all += s
                        t_se += st[0]; t_ref += st[1]; t_dot += st[2]
                        t_q += st[3]; t_max = max(t_max, st[4])
            else:
                vals = gguf.dequantize(name)
                for r in range(rows):
                    p, s, st = quantize_row_fp4(vals[r * cols:(r + 1) * cols])
                    packed_all += p
                    scales_all += s
                    t_se += st[0]; t_ref += st[1]; t_dot += st[2]
                    t_q += st[3]; t_max = max(t_max, st[4])
            entry = DirEntry(name, KIND_FP4, info.dims, rows, cols)
            blobs.append((entry, bytes(packed_all), bytes(scales_all)))
            stats.fp4_params += rows * cols
            stats.se += t_se; stats.ref_sq += t_ref; stats.dot += t_dot
            stats.q_sq += t_q; stats.max_err = max(stats.max_err, t_max)
            stats.per_tensor.append({
                "name": name, "src_type": info.type_name,
                "rows": rows, "cols": cols, "kind": "fp4_g32",
                "rmse": math.sqrt(t_se / max(1, rows * cols)),
                "max_abs_err": t_max})
        elif len(info.dims) == 1:
            vals = gguf.dequantize(name)
            data = struct.pack(f"<{len(vals)}e", *vals)
            entry = DirEntry(name, KIND_FP16, info.dims, info.dims[0], 1)
            blobs.append((entry, data, b""))
            stats.per_tensor.append({
                "name": name, "src_type": info.type_name,
                "rows": info.dims[0], "cols": 1, "kind": "fp16",
                "rmse": 0.0, "max_abs_err": 0.0})
        else:
            raise ValueError(f"tensor {name}: {len(info.dims)}-D not "
                             f"supported (matrices and vectors only)")
        stats.tensors += 1
        stats.params += info.n_elements
        if progress:
            progress(name, stats.tensors, len(gguf.tensors))

    config = {k: _jsonable(v) for k, v in gguf.metadata.items()
              if not k.startswith("tokenizer.")}
    tokenizer = {k[len("tokenizer."):]: _jsonable(v)
                 for k, v in gguf.metadata.items()
                 if k.startswith("tokenizer.")}
    config_b = json.dumps(config, ensure_ascii=False,
                          sort_keys=True).encode("utf-8")
    tok_b = json.dumps(tokenizer, ensure_ascii=False,
                       sort_keys=True).encode("utf-8")

    dir_bytes_len = sum(_DIR.size + len(e.name.encode("utf-8"))
                        for e, _, _ in blobs)
    dir_offset = CONT_HEADER_BYTES
    cursor = _align(dir_offset + dir_bytes_len)
    config_offset = cursor
    cursor = _align(cursor + len(config_b))
    tok_offset = cursor
    cursor = _align(cursor + len(tok_b))
    for entry, data, scales in blobs:
        entry.data_offset = cursor
        entry.data_bytes = len(data)
        cursor = _align(cursor + len(data))
        entry.scales_offset = cursor if scales else 0
        entry.scales_bytes = len(scales)
        cursor = _align(cursor + len(scales))
        entry.crc32 = zlib.crc32(data + scales) & 0xFFFFFFFF
        entries.append(entry)
    total = cursor

    out = bytearray(total)
    _CONT.pack_into(out, 0, b"PIRW", FORMAT_VERSION, CONT_HEADER_BYTES,
                    len(entries), dir_offset, dir_bytes_len,
                    config_offset, len(config_b), tok_offset, len(tok_b),
                    total, GROUP, 0, 0)
    pos = dir_offset
    for entry in entries:
        name_b = entry.name.encode("utf-8")
        dims4 = (list(entry.dims) + [0, 0, 0, 0])[:4]
        _DIR.pack_into(out, pos, len(name_b), entry.kind, len(entry.dims),
                       *dims4, entry.rows, entry.cols,
                       entry.data_offset, entry.data_bytes,
                       entry.scales_offset, entry.scales_bytes,
                       entry.crc32, entry.group, 0)
        pos += _DIR.size
        out[pos:pos + len(name_b)] = name_b
        pos += len(name_b)
    out[config_offset:config_offset + len(config_b)] = config_b
    out[tok_offset:tok_offset + len(tok_b)] = tok_b
    for entry, data, scales in blobs:
        out[entry.data_offset:entry.data_offset + len(data)] = data
        if scales:
            out[entry.scales_offset:
                entry.scales_offset + len(scales)] = scales
    return bytes(out), stats


def build_image(container, *, model_name="", model_id=1, context_len=512,
                eos_token_id=0, bos_token_id=0, source_sha256=b"\x00" * 32,
                font=None, ddr_capacity=DEFAULT_DDR_BYTES):
    if len(container) > ddr_capacity:
        raise ValueError(
            f"container {len(container)} bytes exceeds DDR capacity "
            f"{ddr_capacity}; model does not fit this board")
    if font is None:
        font = placeholder_font()
    if len(font) != 2048:
        raise ValueError(f"font must be 2048 bytes, got {len(font)}")
    weights_sector = 1
    weights_sectors = -(-len(container) // SECTOR)
    font_sector = weights_sector + weights_sectors
    tok_sector = font_sector + 4
    image_sectors = tok_sector + 1
    img = bytearray(image_sectors * SECTOR)
    ctx = min(int(context_len), 0xFFFF)
    _HDR.pack_into(img, 0, b"PIR1", weights_sector, weights_sectors,
                   font_sector, tok_sector, model_id & 0xFF, 0, ctx)
    _EXT.pack_into(img, _HDR.size, FORMAT_VERSION, SECTOR, 0,
                   len(container), zlib.crc32(container) & 0xFFFFFFFF,
                   image_sectors, 0, ddr_capacity,
                   eos_token_id & 0xFFFFFFFF, bos_token_id & 0xFFFFFFFF)
    name_b = model_name.encode("utf-8")[:63]
    img[64:64 + len(name_b)] = name_b
    img[128:160] = source_sha256[:32].ljust(32, b"\x00")
    img[SECTOR:SECTOR + len(container)] = container
    img[font_sector * SECTOR:font_sector * SECTOR + 2048] = font
    tok = bytes(t if 32 <= t < 127 else 0x20 for t in range(256))
    img[tok_sector * SECTOR:tok_sector * SECTOR + 256] = tok
    return bytes(img)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.digest()

# ------------------------------------------------------------ parsing
@dataclass
class ImageInfo:
    weights_sector: int
    weights_sectors: int
    font_sector: int
    tok_sector: int
    model_id: int
    context_len: int
    version: int
    weights_bytes_exact: int
    container_crc32: int
    image_sectors: int
    ddr_capacity: int
    eos_token_id: int
    bos_token_id: int
    model_name: str
    source_sha256: bytes


def parse_header(sector0):
    if len(sector0) < SECTOR:
        raise ValueError("image smaller than one sector")
    magic, w_sec, w_secs, f_sec, t_sec, model_id, _eos, ctx = \
        _HDR.unpack_from(sector0, 0)
    if magic != b"PIR1":
        raise ValueError(f"bad magic {magic!r}; not a Piranha SD image")
    ver, _hb, _flags, exact, crc, img_secs, _base, cap, eos, bos = \
        _EXT.unpack_from(sector0, _HDR.size)
    name = sector0[64:128].split(b"\x00")[0].decode("utf-8", "replace")
    return ImageInfo(w_sec, w_secs, f_sec, t_sec, model_id, ctx, ver,
                     exact, crc, img_secs, cap, eos, bos, name,
                     bytes(sector0[128:160]))


def parse_container(container):
    if len(container) < CONT_HEADER_BYTES:
        raise ValueError("container smaller than its header")
    (magic, ver, _hb, count, dir_off, dir_bytes, cfg_off, cfg_bytes,
     tok_off, tok_bytes, total, group, _flags, _res) = \
        _CONT.unpack_from(container, 0)
    if magic != b"PIRW":
        raise ValueError(f"bad container magic {magic!r}")
    if ver != FORMAT_VERSION:
        raise ValueError(f"unsupported container version {ver}")
    if total > len(container):
        raise ValueError(f"container truncated: header says {total} "
                         f"bytes, have {len(container)}")
    entries = []
    pos = dir_off
    end = dir_off + dir_bytes
    for _ in range(count):
        if pos + _DIR.size > end:
            raise ValueError("directory overruns its region")
        (name_len, kind, ndims, d0, d1, d2, d3, rows, cols,
         data_off, data_bytes, scales_off, scales_bytes,
         crc, grp, _r) = _DIR.unpack_from(container, pos)
        pos += _DIR.size
        name = container[pos:pos + name_len].decode("utf-8")
        pos += name_len
        dims = tuple([d0, d1, d2, d3][:ndims])
        entries.append(DirEntry(name, kind, dims, rows, cols, data_off,
                                data_bytes, scales_off, scales_bytes,
                                crc, grp))
    if pos != end:
        raise ValueError("directory length mismatch")
    for e in entries:
        for off, n in ((e.data_offset, e.data_bytes),
                       (e.scales_offset, e.scales_bytes)):
            if n and (off % DDR_ALIGN or off + n > total):
                raise ValueError(f"tensor {e.name}: region off={off} "
                                 f"bytes={n} misaligned/out of bounds")
        if e.kind == KIND_FP4:
            want_data = e.rows * ((e.cols + 1) // 2
                                  if e.cols % GROUP else e.cols // 2)
            # packed per group: ceil(take/2) summed over groups
            want_data = e.rows * sum(
                (min(GROUP, e.cols - g) + 1) // 2
                for g in range(0, e.cols, GROUP))
            want_scales = e.rows * (-(-e.cols // GROUP))
            if e.data_bytes != want_data or e.scales_bytes != want_scales:
                raise ValueError(f"tensor {e.name}: FP4 sizes "
                                 f"{e.data_bytes}/{e.scales_bytes}, "
                                 f"expected {want_data}/{want_scales}")
        elif e.kind == KIND_FP16:
            if e.data_bytes != e.rows * 2 or e.scales_bytes:
                raise ValueError(f"tensor {e.name}: bad FP16 size")
        else:
            raise ValueError(f"tensor {e.name}: unknown kind {e.kind}")
    config = json.loads(container[cfg_off:cfg_off + cfg_bytes]
                        .decode("utf-8"))
    tokenizer = json.loads(container[tok_off:tok_off + tok_bytes]
                           .decode("utf-8"))
    return {"version": ver, "group": group, "total_bytes": total,
            "entries": entries, "config": config, "tokenizer": tokenizer}


def simulate_boot(img):
    """Mirror poc/rtl/boot_dma.v exactly: header sector, weights ->
    DDR byte array at address 0, 4 font sectors, 1 token-table
    sector. Returns (info, ddr bytes, font bytes, tok bytes)."""
    if len(img) % SECTOR:
        raise ValueError("image is not a whole number of 512B sectors")
    info = parse_header(img[:SECTOR])
    need = (info.tok_sector + 1) * SECTOR
    if len(img) < need:
        raise ValueError(f"image truncated: {len(img)} < {need} bytes")
    if info.weights_sector != 1:
        raise ValueError("weights_sector must be 1 in format v1")
    if info.font_sector != 1 + info.weights_sectors or \
            info.tok_sector != info.font_sector + 4:
        raise ValueError("region sectors not contiguous as boot_dma "
                         "expects (weights, font+4, tokentab)")
    ddr = bytearray(info.weights_sectors * SECTOR)
    src = info.weights_sector * SECTOR
    ddr[:] = img[src:src + len(ddr)]
    font = img[info.font_sector * SECTOR:
               info.font_sector * SECTOR + 2048]
    tok = img[info.tok_sector * SECTOR:info.tok_sector * SECTOR + 256]
    return info, bytes(ddr), font, tok


def verify_image(img, gguf_path=None):
    """Full check: boot simulation, CRCs, directory bounds, and (with
    --gguf) dequantised round-trip error vs the source tensors."""
    info, ddr, font, tok = simulate_boot(img)
    report = {"model_name": info.model_name, "model_id": info.model_id,
              "format_version": info.version,
              "image_sectors": info.image_sectors,
              "image_bytes": len(img),
              "weights_bytes_exact": info.weights_bytes_exact,
              "ddr_capacity": info.ddr_capacity,
              "eos_token_id": info.eos_token_id,
              "bos_token_id": info.bos_token_id,
              "source_sha256": info.source_sha256.hex(),
              "font_bytes": len(font), "tokentab_bytes": len(tok)}
    if info.weights_bytes_exact > info.ddr_capacity:
        raise ValueError("weights exceed declared DDR capacity")
    container = ddr[:info.weights_bytes_exact]
    crc = zlib.crc32(container) & 0xFFFFFFFF
    if crc != info.container_crc32:
        raise ValueError(f"container CRC32 mismatch: header "
                         f"{info.container_crc32:08x}, computed {crc:08x}")
    report["container_crc32"] = f"{crc:08x}"
    parsed = parse_container(container)
    report["tensors"] = len(parsed["entries"])
    report["config_keys"] = sorted(parsed["config"].keys())
    toks = parsed["tokenizer"].get("ggml.tokens", [])
    report["tokenizer_tokens"] = len(toks)
    for e in parsed["entries"]:
        data = container[e.data_offset:e.data_offset + e.data_bytes]
        scales = container[e.scales_offset:
                           e.scales_offset + e.scales_bytes] \
            if e.scales_bytes else b""
        if (zlib.crc32(data + scales) & 0xFFFFFFFF) != e.crc32:
            raise ValueError(f"tensor {e.name}: CRC32 mismatch")
    report["tensor_crcs"] = "all ok"
    if gguf_path:
        report["round_trip"] = _round_trip(container, parsed, gguf_path)
    return report


def _round_trip(container, parsed, gguf_path):
    stats = ConvertStats()
    with GGUFFile(gguf_path) as gguf:
        by_name = {e.name: e for e in parsed["entries"]}
        if set(by_name) != set(gguf.tensors):
            raise ValueError("tensor set differs from source GGUF: "
                             f"missing={sorted(set(gguf.tensors)-set(by_name))[:5]} "
                             f"extra={sorted(set(by_name)-set(gguf.tensors))[:5]}")
        for name, info in gguf.tensors.items():
            e = by_name[name]
            if tuple(info.dims) != tuple(e.dims):
                raise ValueError(f"tensor {name}: dims {e.dims} != "
                                 f"source {info.dims}")
            data = container[e.data_offset:e.data_offset + e.data_bytes]
            if e.kind == KIND_FP16:
                got = list(struct.unpack(f"<{e.rows}e", data))
                want = gguf.dequantize(name)
                err = max((abs(a - b) for a, b in zip(got, want)),
                          default=0.0)
                stats.per_tensor.append({"name": name, "kind": "fp16",
                                         "max_abs_err": err})
                continue
            scales = container[e.scales_offset:
                               e.scales_offset + e.scales_bytes]
            per_row_packed = e.data_bytes // e.rows
            per_row_scales = e.scales_bytes // e.rows
            t_se = t_ref = t_dot = t_q = t_max = 0.0
            chunk = max(1, (1 << 20) // max(1, e.cols))
            per_w = _BLOCK[info.type_id][0]
            for r0 in range(0, e.rows, chunk):
                rows = range(r0, min(e.rows, r0 + chunk))
                if e.cols % per_w == 0:
                    src_rows = gguf.dequantize_rows(name, rows)
                else:
                    vals = gguf.dequantize(name)
                    src_rows = [vals[r * e.cols:(r + 1) * e.cols]
                                for r in rows]
                for i, src in enumerate(src_rows):
                    r = r0 + i
                    got = dequantize_row_fp4(
                        data[r * per_row_packed:(r + 1) * per_row_packed],
                        scales[r * per_row_scales:(r + 1) * per_row_scales],
                        e.cols)
                    for a, b in zip(src, got):
                        d = a - b
                        t_se += d * d; t_ref += a * a
                        t_dot += a * b; t_q += b * b
                        if abs(d) > t_max:
                            t_max = abs(d)
            stats.fp4_params += e.rows * e.cols
            stats.se += t_se; stats.ref_sq += t_ref; stats.dot += t_dot
            stats.q_sq += t_q; stats.max_err = max(stats.max_err, t_max)
            stats.per_tensor.append({
                "name": name, "kind": "fp4_g32",
                "rmse": math.sqrt(t_se / max(1, e.rows * e.cols)),
                "max_abs_err": t_max})
    out = stats.summary()
    out["worst_tensors"] = sorted(
        stats.per_tensor, key=lambda t: -t.get("rmse", 0.0))[:5]
    return out

# --------------------------------------------------------- card writer
def _device_size(f, path):
    try:
        return os.fstat(f.fileno()).st_size or None
    except OSError:
        return None


def _linux_mounted_devices():
    mounted = set()
    try:
        with open("/proc/mounts") as fh:
            for line in fh:
                dev = line.split()[0]
                if dev.startswith("/dev/"):
                    mounted.add(os.path.realpath(dev))
    except OSError:
        pass
    return mounted


def write_card(img, device, *, confirmed=False, allow_file=False):
    """Write image sectors to a raw device/file and read them back.
    Refuses without explicit confirmation; on Linux refuses mounted
    devices. This erases the start of the card: there is no undo."""
    if not confirmed:
        raise ValueError("refusing to write a card without "
                         "--yes-erase-card (this destroys the card's "
                         "existing contents from sector 0)")
    if len(img) % SECTOR:
        raise ValueError("image is not sector-aligned")
    is_file = os.path.isfile(device)
    if is_file and not allow_file:
        raise ValueError(f"{device} is a regular file; pass "
                         f"--allow-file only for testing")
    if sys.platform.startswith("linux") and not is_file and not allow_file:
        real = os.path.realpath(device)
        if real in _linux_mounted_devices():
            raise ValueError(f"{device} ({real}) has mounted "
                             f"filesystems; unmount it first")
        if not real.startswith("/dev/"):
            raise ValueError(f"{device} is not a device under /dev")
    if sys.platform == "win32" and not is_file and not allow_file and \
            not device.startswith("\\\\.\\PhysicalDrive"):
        raise ValueError("on Windows the target must look like "
                         r"\\.\PhysicalDrive2 (run as Administrator; "
                         "check the number in Disk Management)")
    flags = os.O_RDWR
    if is_file or allow_file:
        flags |= os.O_CREAT | os.O_TRUNC
    fd = os.open(device, flags, 0o644)
    try:
        with os.fdopen(fd, "r+b", buffering=0) as f:
            size = _device_size(f, device)
            if size and size < len(img):
                raise ValueError(f"target is {size} bytes, image needs "
                                 f"{len(img)}")
            f.seek(0)
            for off in range(0, len(img), 1 << 20):
                f.write(img[off:off + (1 << 20)])
            f.flush()
            os.fsync(f.fileno())
            f.seek(0)
            back = bytearray()
            while len(back) < len(img):
                chunk = f.read(min(1 << 20, len(img) - len(back)))
                if not chunk:
                    break
                back += chunk
    except PermissionError as exc:
        raise ValueError(f"permission denied opening {device}: on "
                         f"Linux use sudo / card-reader permissions; "
                         f"on Windows run as Administrator") from exc
    if bytes(back) != img:
        raise ValueError("read-back verification FAILED: card contents "
                         "differ from the image; do not use this card")
    return {"device": device, "bytes_written": len(img),
            "sectors": len(img) // SECTOR, "readback": "exact match",
            "sha256": hashlib.sha256(img).hexdigest()}

# ----------------------------------------------------------------- CLI
def _print(obj):
    print(json.dumps(obj, indent=2, ensure_ascii=False, default=str))


def cmd_convert(a):
    font = open(a.font, "rb").read() if a.font else None
    with GGUFFile(a.gguf) as gguf:
        meta = gguf.metadata
        arch = meta.get("general.architecture", "")
        name = a.name or meta.get("general.name") or \
            os.path.splitext(os.path.basename(a.gguf))[0]
        ctx = a.context or meta.get(f"{arch}.context_length", 512)
        eos = meta.get("tokenizer.ggml.eos_token_id", 0)
        bos = meta.get("tokenizer.ggml.bos_token_id", 0)
        done = [0]

        def progress(tname, i, total):
            if i - done[0] >= 25 or i == total:
                done[0] = i
                print(f"  [{i}/{total}] {tname}", file=sys.stderr)
        container, stats = build_container(
            gguf, progress=progress if a.progress else None)
    img = build_image(container, model_name=name, model_id=a.model_id,
                      context_len=int(ctx), eos_token_id=int(eos or 0),
                      bos_token_id=int(bos or 0),
                      source_sha256=sha256_file(a.gguf), font=font,
                      ddr_capacity=a.ddr_mib * (1 << 20))
    with open(a.out, "wb") as f:
        f.write(img)
    report = verify_image(img)
    report.update({"out": a.out, "source": a.gguf,
                   "container_bytes": len(container),
                   "conversion": stats.summary()})
    _print(report)
    return 0


def cmd_inspect(a):
    with open(a.image, "rb") as f:
        img = f.read()
    info, ddr, _font, _tok = simulate_boot(img)
    parsed = parse_container(ddr[:info.weights_bytes_exact])
    _print({"model_name": info.model_name, "format_version": info.version,
            "image_sectors": info.image_sectors,
            "weights_bytes_exact": info.weights_bytes_exact,
            "ddr_capacity": info.ddr_capacity,
            "eos_token_id": info.eos_token_id,
            "bos_token_id": info.bos_token_id,
            "config": parsed["config"],
            "tokenizer_tokens":
                len(parsed["tokenizer"].get("ggml.tokens", [])),
            "tensors": [{"name": e.name, "kind":
                         "fp4_g32" if e.kind == KIND_FP4 else "fp16",
                         "dims": list(e.dims), "rows": e.rows,
                         "cols": e.cols, "ddr_offset": e.data_offset,
                         "bytes": e.data_bytes + e.scales_bytes}
                        for e in parsed["entries"]]})
    return 0


def cmd_verify(a):
    with open(a.image, "rb") as f:
        img = f.read()
    _print(verify_image(img, gguf_path=a.gguf))
    print("VERIFY OK")
    return 0


def cmd_simulate(a):
    """Boot-loader simulation: sectors -> DDR/font/tok, then report
    what the board would hold. No hardware involved."""
    with open(a.image, "rb") as f:
        img = f.read()
    info, ddr, font, tok = simulate_boot(img)
    parsed = parse_container(ddr[:info.weights_bytes_exact])
    _print({"boot": "PIR1 header ok",
            "ddr_bytes_loaded": len(ddr),
            "ddr_first16": ddr[:16].hex(),
            "container_tensors": len(parsed["entries"]),
            "font_bytes": len(font),
            "font_sha256": hashlib.sha256(font).hexdigest(),
            "tokentab_printable":
                tok[32:127].decode("ascii", "replace"),
            "model_name": info.model_name})
    print("SIMULATE OK")
    return 0


def cmd_write_card(a):
    with open(a.image, "rb") as f:
        img = f.read()
    verify_image(img)          # never write an image that fails checks
    _print(write_card(img, a.device, confirmed=a.yes_erase_card,
                      allow_file=a.allow_file))
    print("WRITE OK")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="piranha_sd",
        description="GGUF -> Piranha raw SD image (PIR1/PIRW), "
                    "verify, simulate the boot loader, write cards.")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("convert", help="GGUF -> SD image file")
    c.add_argument("gguf")
    c.add_argument("out")
    c.add_argument("--name", help="model name stored in header")
    c.add_argument("--model-id", type=int, default=1)
    c.add_argument("--context", type=int,
                   help="context_len for header (default: from GGUF)")
    c.add_argument("--font", help="2048-byte 8x16 font file")
    c.add_argument("--ddr-mib", type=int, default=1024,
                   help="DDR capacity limit in MiB (default 1024)")
    c.add_argument("--progress", action="store_true")
    c.set_defaults(fn=cmd_convert)

    i = sub.add_parser("inspect", help="show image header/directory")
    i.add_argument("image")
    i.set_defaults(fn=cmd_inspect)

    v = sub.add_parser("verify", help="CRC + boot simulation checks")
    v.add_argument("image")
    v.add_argument("--gguf", help="also round-trip vs source GGUF")
    v.set_defaults(fn=cmd_verify)

    s = sub.add_parser("simulate", help="simulate boot_dma sector load")
    s.add_argument("image")
    s.set_defaults(fn=cmd_simulate)

    w = sub.add_parser("write-card",
                       help="write image to a raw SD card (ERASES it)")
    w.add_argument("image")
    w.add_argument("device",
                   help=r"Linux /dev/sdX or /dev/mmcblkN; "
                        r"Windows \\.\PhysicalDriveN")
    w.add_argument("--yes-erase-card", action="store_true",
                   help="required: confirms destroying card contents")
    w.add_argument("--allow-file", action="store_true",
                   help="allow a regular file target (testing only)")
    w.set_defaults(fn=cmd_write_card)

    a = p.parse_args(argv)
    try:
        return a.fn(a)
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
