import math, struct, sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from piranha_host.gguf import parse_gguf, T_STRING,T_UINT32,T_FLOAT32,T_ARRAY
from piranha_host.quant import (quantize_tensor,dequantize_tensor,enc_fp4,dec_fp4,
    dequant_q4k_block,convert_q4k_tensor,conversion_plan)
from piranha_host.descriptor import (Descriptor,build_layer_program,
    build_decode_program,program_bytes,OP_RUN,OP_VEC)
from piranha_host.simulator import (matvec,rmsnorm,rope,silu,softmax,swiglu,
    KVCache,decode_demo,TINY_CFG)
from piranha_host.perf import estimate,table
from piranha_host import protocol
from piranha_host.backend import SimulatorBackend,USBBackend
from piranha_host.demo_tests import run_demo_tests,DEMO_PROMPTS

def s(x): b=x.encode(); return struct.pack("<Q",len(b))+b
def synthetic_gguf():
    meta=[("general.architecture",T_STRING,s("qwen2")),
          ("general.name",T_STRING,s("synthetic-qwen")),
          ("qwen2.block_count",T_UINT32,struct.pack("<I",24)),
          ("qwen2.embedding_length",T_UINT32,struct.pack("<I",896)),
          ("qwen2.feed_forward_length",T_UINT32,struct.pack("<I",4864)),
          ("qwen2.attention.head_count",T_UINT32,struct.pack("<I",14)),
          ("qwen2.attention.head_count_kv",T_UINT32,struct.pack("<I",2)),
          ("qwen2.attention.layer_norm_rms_epsilon",T_FLOAT32,struct.pack("<f",1e-6)),
          ("tokenizer.ggml.tokens",T_ARRAY,struct.pack("<IQ",T_STRING,3)+s("a")+s("b")+s("c"))]
    tensors=[("token_embd.weight",(896,151936),12,0),
             ("blk.0.attn_q.weight",(896,896),12,4096),
             ("blk.0.attn_norm.weight",(896,),0,8192)]
    out=b"GGUF"+struct.pack("<IQQ",3,len(tensors),len(meta))
    for k,t,v in meta: out+=s(k)+struct.pack("<I",t)+v
    for name,dims,ty,off in tensors:
        out+=s(name)+struct.pack("<I",len(dims))
        for d in dims: out+=struct.pack("<Q",d)
        out+=struct.pack("<IQ",ty,off)
    out+=b"\0"*((32-len(out)%32)%32)
    return out

class TestGGUF(unittest.TestCase):
    def test_parse_and_qwen_config(self):
        g=parse_gguf(synthetic_gguf())
        self.assertEqual(g.version,3); self.assertEqual(len(g.tensors),3)
        cfg=g.qwen_config()
        self.assertEqual(cfg["block_count"],24)
        self.assertEqual(cfg["embedding_length"],896)
        self.assertEqual(cfg["vocab_size"],3)
        self.assertEqual(g.tensor("blk.0.attn_q.weight").type_name,"Q4_K")
    def test_bad_magic(self):
        with self.assertRaises(ValueError): parse_gguf(b"NOPE"+b"\0"*32)
    def test_conversion_plan(self):
        plan=conversion_plan(parse_gguf(synthetic_gguf()))
        self.assertTrue(plan["fits_1gb"]); self.assertGreater(plan["total_bytes"],0)

class TestQuant(unittest.TestCase):
    def test_fp4_roundtrip_codes(self):
        for c in range(16): self.assertEqual(enc_fp4(dec_fp4(c)),c)
    def test_tensor_roundtrip_error_bounded(self):
        vals=[math.sin(i*0.37)*2 for i in range(256)]
        packed,scales,stats=quantize_tensor(vals)
        rec=dequantize_tensor(packed,scales,len(vals))
        self.assertLess(stats["rmse"],0.15)
        self.assertAlmostEqual(stats["bytes_per_weight"],0.5625)
        self.assertEqual(len(rec),256)
    def test_q4k_block_known(self):
        # d=1,dmin=0, scales all 1 (low6), qs nibbles all 2 -> all values 2
        block=struct.pack("<ee",1.0,0.0)+bytes([1,1,1,1,0,0,0,0,0,0,0,0])+bytes([0x22]*128)
        out=dequant_q4k_block(block)
        self.assertEqual(len(out),256)
        self.assertTrue(all(abs(v-2.0)<1e-6 for v in out[:128]))
    def test_convert_q4k(self):
        block=struct.pack("<ee",0.5,0.0)+bytes([2,2,2,2,0,0,0,0,0,0,0,0])+bytes([0x11]*128)
        packed,scales,stats=convert_q4k_tensor(block,256)
        self.assertEqual(stats["source"],"Q4_K"); self.assertLess(stats["rmse"],0.2)

class TestDescriptor(unittest.TestCase):
    def test_encode_decode_roundtrip(self):
        d=Descriptor(OP_RUN,tile_mask=0xFF,len_words=56,dst_addr32=0x1000,
                     src_addr64=0x2000,event_id=0x91,batch=1)
        e=Descriptor.decode(d.to_bytes())
        self.assertEqual((e.op,e.tile_mask,e.len_words,e.event_id),(OP_RUN,0xFF,56,0x91))
    def test_wide_mask(self):
        d=Descriptor(OP_RUN,tile_mask=(1<<16)-1,len_words=4)
        e=Descriptor.decode(d.to_bytes(ntile=32))
        self.assertEqual(e.tile_mask,(1<<16)-1)
    def test_validation(self):
        with self.assertRaises(ValueError): Descriptor(OP_RUN,tile_mask=0).validate()
        with self.assertRaises(ValueError): Descriptor(OP_RUN,tile_mask=1<<9).validate(8)
    def test_layer_program_shape(self):
        cfg={"hidden":896,"kv_dim":128,"ffn":4864}
        steps=build_layer_program(cfg,ntile=8)
        kinds=[s.meta["kind"] for s in steps]
        self.assertEqual(kinds[0],"cfg_kv"); self.assertEqual(kinds[-1],"barrier")
        self.assertEqual(kinds.count("run"),7)
        self.assertEqual(len(program_bytes(steps))%32,0)
    def test_decode_program_layers(self):
        cfg=dict(TINY_CFG)
        steps=build_decode_program(cfg,ntile=8)
        self.assertGreater(len(steps),50)

class TestSimulator(unittest.TestCase):
    def test_ops(self):
        self.assertEqual(matvec([[1,2],[3,4]],[1,1]),[3,7])
        self.assertAlmostEqual(sum(softmax([1,2,3])),1.0)
        self.assertAlmostEqual(silu(0),0.0)
        self.assertEqual(len(rmsnorm([1,2,3,4],[1]*4)),4)
        r=rope([1,0,0,1],0); self.assertEqual(r,[1,0,0,1])
        self.assertEqual(swiglu([0,0],[5,5]),[0,0])
    def test_kv_attention(self):
        kv=KVCache(1,2); kv.append(0,[1,0],[10,0]); kv.append(0,[0,1],[0,20])
        out=kv.attend(0,[1,0],2)
        self.assertGreater(out[0],out[1])
    def test_decode_demo_deterministic(self):
        a=decode_demo(n_tokens=6); b=decode_demo(n_tokens=6)
        self.assertEqual(a["generated"],b["generated"])
        self.assertEqual(len(a["generated"]),6)
        self.assertGreater(a["cycles"],0)

class TestPerfProtocolBackend(unittest.TestCase):
    def test_estimates_in_demo_range(self):
        # Jeff acceptance: 1-13 tok/s fine for demo
        mid=estimate("Qwen2.5-0.5B",8,4.0,0.55)
        self.assertTrue(1<=mid["est_tok_s"]<=13,mid)
        low=estimate("Qwen2.5-1.5B",8,2.0,0.40)
        self.assertGreaterEqual(low["est_tok_s"],0.5)
        self.assertEqual(len(table()),12)
    def test_frame_roundtrip_and_crc(self):
        f=protocol.encode_frame(protocol.OPS["DESC"],b"x"*32)
        op,payload=protocol.decode_frame(f)
        self.assertEqual((op,payload),(protocol.OPS["DESC"],b"x"*32))
        bad=bytearray(f); bad[-1]^=1
        with self.assertRaises(ValueError): protocol.decode_frame(bytes(bad))
    def test_load_chunks(self):
        frames=protocol.load_weight_frames(0,b"y"*2000)
        self.assertGreater(len(frames),3)
        for f in frames: protocol.decode_frame(f)
    def test_backends(self):
        self.assertEqual(len(SimulatorBackend().generate([1,2],n=4)),4)
        usb=USBBackend("COM5")
        self.assertTrue(usb.status()["untested"])
        with self.assertRaises(NotImplementedError): usb.generate([1])

class TestDemoTests(unittest.TestCase):
    def test_runner_records_metrics(self):
        rep=run_demo_tests(SimulatorBackend(),DEMO_PROMPTS[:2])
        self.assertEqual(len(rep["results"]),2)
        for r in rep["results"]:
            self.assertIn("ttft_s",r); self.assertIn("tok_s_wall",r)
            self.assertEqual(r["greedy_match_frac"],1.0)
if __name__=="__main__": unittest.main()
