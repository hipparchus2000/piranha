
"""Pluggable backends: simulator now; USB stub UNTESTED on hardware."""
from __future__ import annotations
from . import protocol
from .simulator import decode_demo

class SimulatorBackend:
    name="simulator"
    def load_model(self,path=None): return {"status":"synthetic tiny model (no GGUF loaded)"}
    def generate(self,prompt_tokens,n=16):
        r=decode_demo(n_tokens=n,prompt=tuple(prompt_tokens) or (1,))
        return r["generated"]
    def status(self): return {"backend":self.name,"hardware":False}

class USBBackend:
    """USB serial (BL616 UART) / USB3 stub. UNTESTED ON HARDWARE.

    Framing is real (protocol.py, matches board RTL); transport and
    board-side DDR/USB3 path are not proven. Requires pyserial for
    serial on Windows (pip install pyserial); stdlib has no serial.
    """
    name="usb-stub-untested"
    def __init__(self,port=None,baud=115200):
        self.port=port; self.baud=baud; self._ser=None
    def connect(self):
        try:
            import serial  # optional, not stdlib
        except ImportError as e:
            raise RuntimeError("pyserial not installed: pip install pyserial "
                               "(USB backend untested on hardware)") from e
        if not self.port: raise RuntimeError("no COM port given, e.g. COM5")
        self._ser=serial.Serial(self.port,self.baud,timeout=2)
        return self.hello()
    def _send(self,frame):
        if self._ser is None: raise RuntimeError("not connected (untested stub)")
        self._ser.write(frame)
    def hello(self):
        self._send(protocol.encode_frame(protocol.OPS["HELLO"]))
        return {"status":"HELLO sent; reply parsing untested on hardware"}
    def load_weights(self,addr,data):
        for f in protocol.load_weight_frames(addr,data): self._send(f)
        return {"frames":len(protocol.load_weight_frames(addr,data)),
                "note":"chunked LOAD_MODEL; DDR3 binding not proven"}
    def send_descriptors(self,desc_bytes):
        frames=protocol.chunk_frames(protocol.OPS["DESC"],desc_bytes)
        for f in frames: self._send(f)
        return {"frames":len(frames)}
    def generate(self,prompt_tokens,n=16):
        raise NotImplementedError(
            "USB generate path untested: needs board DDR3 IP, USB stack, "
            "timing derate and first programming. Use simulator backend.")
    def status(self): return {"backend":self.name,"hardware":False,
                               "port":self.port,"untested":True}
