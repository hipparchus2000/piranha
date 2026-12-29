#!/usr/bin/env python3
"""Tests for piranha_sd. Run: python3 -m unittest discover -s tests -v
(or py -m unittest on Windows). Stdlib only."""
import math
import os
import random
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tool"))
import piranha_sd as ps


def _kv_str(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def write_synthetic_gguf(path):
    """Small GGUF v3: F32 norm, Q8_0 matrix, Q4_K matrix, F16 vector,
    tokenizer + config metadata. Returns expected dequantised values."""
    rng = random.Random(42)
    tensors = []  # (name, dims, type_id, data bytes)

    norm = [rng.gauss(0, 0.1) for _ in range(64)]
    tensors.append(("blk.0.attn_norm.weight", (64,), ps.GGML_F32,
                    struct.pack("<64f", *norm)))

    # Q8_0 matrix: cols=64 (2 blocks/row), rows=8
    q8_vals = []
    q8 = bytearray()
    for _r in range(8):
        for _b in range(2):
            d = 0.01
            qs = [rng.randint(-127, 127) for _ in range(32)]
            q8 += struct.pack("<e", d) + struct.pack("<32b", *qs)
            q8_vals.extend(d * q for q in qs)
    tensors.append(("blk.0.attn_q.weight", (64, 8), ps.GGML_Q8_0, bytes(q8)))

    # Q4_K matrix: cols=256 (1 block/row), rows=4, simple scales
    q4k_vals = []
    q4k = bytearray()
    for _r in range(4):
        d, dmin = 0.02, 0.001
        scales = bytes([4] * 12)          # sub-block scale/min = 4/4-ish
        qs = bytes(rng.randint(0, 255) for _ in range(128))
        blk = struct.pack("<ee", d, dmin) + scales + qs
        q4k += blk
        q4k_vals.extend(ps.dequantize_block(ps.GGML_Q4_K, blk, 256))
    tensors.append(("blk.0.ffn_down.weight", (256, 4), ps.GGML_Q4_K,
                    bytes(q4k)))

    bias = [rng.gauss(0, 0.01) for _ in range(16)]
    tensors.append(("blk.0.attn_q.bias", (16,), ps.GGML_F16,
                    struct.pack("<16e", *bias)))

    meta = []
    meta.append(("general.architecture", 8, _kv_str("llama")))
    meta.append(("general.name", 8, _kv_str("SyntheticTest")))
    meta.append(("llama.context_length", 4, struct.pack("<I", 2048)))
    meta.append(("llama.embedding_length", 4, struct.pack("<I", 64)))
    meta.append(("tokenizer.ggml.model", 8, _kv_str("gpt2")))
    toks = ["<unk>", "<s>", "</s>", "hello", " world"]
    arr = struct.pack("<IQ", 8, len(toks)) + b"".join(_kv_str(t) for t in toks)
    meta.append(("tokenizer.ggml.tokens", 9, arr))
    meta.append(("tokenizer.ggml.eos_token_id", 4, struct.pack("<I", 2)))
    meta.append(("tokenizer.ggml.bos_token_id", 4, struct.pack("<I", 1)))

    out = bytearray()
    out += b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta))
    for key, t, val in meta:
        out += _kv_str(key) + struct.pack("<I", t) + val
    offset = 0
    for name, dims, type_id, data in tensors:
        out += _kv_str(name) + struct.pack("<I", len(dims))
        out += struct.pack(f"<{len(dims)}Q", *dims)
        out += struct.pack("<IQ", type_id, offset)
        offset += len(data)
    out += b"\x00" * ((-len(out)) % 32)
    for _n, _d, _t, data in tensors:
        out += data
    with open(path, "wb") as f:
        f.write(out)
    return {"norm": norm, "q8": q8_vals, "q4k": q4k_vals, "bias": bias}


class TestCodecs(unittest.TestCase):
    def test_fp4_round_trip_all_codes(self):
        for code in range(16):
            v = ps.fp4_decode(code)
            if v == 0:
                continue
            self.assertEqual(ps.fp4_encode(v), code)

    def test_fp4_ties_to_even(self):
        self.assertEqual(ps.fp4_encode(0.25), 0)    # tie 0 vs 0.5 -> 0
        self.assertEqual(ps.fp4_encode(0.75), 2)    # tie 0.5 vs 1 -> 1.0
        self.assertEqual(ps.fp4_encode(-3.5), 0x8 | 6)
        self.assertEqual(ps.fp4_encode(100.0), 7)   # saturate

    def test_fp8_round_trip(self):
        for code in range(0x7F):
            self.assertEqual(ps.fp8_e4m3_encode(ps.fp8_e4m3_decode(code)),
                             code)
        self.assertTrue(math.isnan(ps.fp8_e4m3_decode(0x7F)))
        self.assertEqual(ps.fp8_e4m3_decode(0x7E), 448.0)

    def test_quantize_row_exact_zero_and_bounds(self):
        packed, scales, st = ps.quantize_row_fp4([0.0] * 32)
        self.assertEqual(scales, b"\x00")
        self.assertEqual(ps.dequantize_row_fp4(packed, scales, 32),
                         [0.0] * 32)
        row = [0.1 * i - 1.6 for i in range(32)]
        packed, scales, st = ps.quantize_row_fp4(row)
        got = ps.dequantize_row_fp4(packed, scales, 32)
        self.assertLess(max(abs(a - b) for a, b in zip(row, got)), 0.3)


class TestEndToEnd(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.gguf = os.path.join(self.dir, "synth.gguf")
        self.expected = write_synthetic_gguf(self.gguf)
        self.img_path = os.path.join(self.dir, "synth.img")

    def convert(self, **kw):
        with ps.GGUFFile(self.gguf) as g:
            container, stats = ps.build_container(g)
            meta = g.metadata
        img = ps.build_image(
            container, model_name=meta["general.name"],
            context_len=meta["llama.context_length"],
            eos_token_id=2, bos_token_id=1,
            source_sha256=ps.sha256_file(self.gguf), **kw)
        with open(self.img_path, "wb") as f:
            f.write(img)
        return img, container, stats

    def test_convert_verify_round_trip(self):
        img, container, stats = self.convert()
        self.assertEqual(len(img) % ps.SECTOR, 0)
        report = ps.verify_image(img, gguf_path=self.gguf)
        self.assertEqual(report["tensors"], 4)
        self.assertEqual(report["tokenizer_tokens"], 5)
        self.assertEqual(report["eos_token_id"], 2)
        rt = report["round_trip"]
        self.assertEqual(rt["fp4_params"], 64 * 8 + 256 * 4)
        self.assertGreater(rt["cosine"], 0.99)
        self.assertLess(rt["rel_frobenius"], 0.15)
        # conversion stats and independent round-trip must agree
        self.assertAlmostEqual(stats.summary()["rmse_vs_source"],
                               rt["rmse_vs_source"], places=9)

    def test_pir1_header_matches_boot_dma(self):
        img, _c, _s = self.convert()
        magic, w_sec, w_secs, f_sec, t_sec, mid, eos, ctx = \
            ps._HDR.unpack_from(img, 0)
        self.assertEqual(magic, b"PIR1")
        self.assertEqual(w_sec, 1)
        self.assertEqual(f_sec, 1 + w_secs)
        self.assertEqual(t_sec, f_sec + 4)
        self.assertEqual(ctx, 2048)
        info, ddr, font, tok = ps.simulate_boot(img)
        self.assertEqual(len(font), 2048)
        self.assertEqual(tok[32:127], bytes(range(32, 127)))
        self.assertTrue(ddr.startswith(b"PIRW"))

    def test_corruption_detected(self):
        img, _c, _s = self.convert()
        bad = bytearray(img)
        bad[ps.SECTOR + 500] ^= 0xFF          # inside container
        with self.assertRaises(ValueError):
            ps.verify_image(bytes(bad))
        bad2 = bytearray(img)
        bad2[0] = ord("X")
        with self.assertRaises(ValueError):
            ps.verify_image(bytes(bad2))
        with self.assertRaises(ValueError):
            ps.verify_image(img[:ps.SECTOR * 2])   # truncated

    def test_ddr_capacity_refused(self):
        with self.assertRaises(ValueError):
            self.convert(ddr_capacity=1024)

    def test_write_card_file_and_refusals(self):
        img, _c, _s = self.convert()
        target = os.path.join(self.dir, "card.bin")
        with self.assertRaises(ValueError):   # no confirmation
            ps.write_card(img, target, allow_file=True)
        with open(target, "wb") as f:
            f.write(b"x")
        with self.assertRaises(ValueError):   # file without --allow-file
            ps.write_card(img, target, confirmed=True)
        result = ps.write_card(img, target, confirmed=True, allow_file=True)
        self.assertEqual(result["readback"], "exact match")
        with open(target, "rb") as f:
            self.assertEqual(f.read(), img)
        # and the written card image verifies standalone
        with open(target, "rb") as fh:
            ps.verify_image(fh.read(), gguf_path=self.gguf)

    def test_cli(self):
        self.assertEqual(ps.main(["convert", self.gguf, self.img_path]), 0)
        self.assertEqual(ps.main(["verify", self.img_path,
                                  "--gguf", self.gguf]), 0)
        self.assertEqual(ps.main(["simulate", self.img_path]), 0)
        self.assertEqual(ps.main(["inspect", self.img_path]), 0)
        target = os.path.join(self.dir, "card2.bin")
        self.assertEqual(ps.main(["write-card", self.img_path, target]), 1)
        self.assertEqual(ps.main(["write-card", self.img_path, target,
                                  "--yes-erase-card", "--allow-file"]), 0)


if __name__ == "__main__":
    unittest.main()
