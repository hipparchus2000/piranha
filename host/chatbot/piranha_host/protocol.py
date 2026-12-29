
"""Host wire framing, aligned with existing board protocol.

Frame: [0xA5][version=1][op][len16 LE][payload][crc32 LE],
CRC-32/IEEE over version..payload. Matches
piranha repo variants/local/host/piranha_host.py and
rtl/board/host_proto.v. MAX_PAYLOAD 512 in stage-1 board path.
"""
from __future__ import annotations
import binascii, struct
SYNC=0xA5; VERSION=1; MAX_PAYLOAD=512
OPS={"HELLO":0x01,"STATUS":0x02,"LOAD_MODEL":0x03,"DESC":0x04,"RUN":0x05,
     "SET_PARAMS":0x06,"PROMPT":0x07,"DECODE":0x08,"RESET_SESSION":0x09,
     "SD_LOAD":0x0A,"SD_INIT":0x0B,"LAYER":0x0C,"VEC_LOAD":0x0D,"VEC_READ":0x0E,
     "TOKEN":0x81,"ACK":0x82,"ERROR":0x83}
def encode_frame(op,payload=b""):
    if len(payload)>MAX_PAYLOAD: raise ValueError("payload > MAX_PAYLOAD")
    body=struct.pack("<BBH",VERSION,op,len(payload))+payload
    return bytes([SYNC])+body+struct.pack("<I",binascii.crc32(body)&0xFFFFFFFF)
def decode_frame(data):
    if len(data)<9 or data[0]!=SYNC: raise ValueError("bad frame")
    ver,op,length=struct.unpack_from("<BBH",data,1)
    if ver!=VERSION: raise ValueError("bad_version")
    if length>MAX_PAYLOAD or len(data)!=9+length: raise ValueError("bad length")
    payload=data[5:5+length]
    (crc,)=struct.unpack_from("<I",data,5+length)
    if crc!=binascii.crc32(data[1:5+length])&0xFFFFFFFF: raise ValueError("bad_crc")
    return op,payload
def chunk_frames(op,data,header=b""):
    """Split a large blob (weights/descriptors) into <=512B frames.
    Payload: header + chunk. Caller supplies addr/seq in header."""
    room=MAX_PAYLOAD-len(header)
    return [encode_frame(op,header+data[i:i+room]) for i in range(0,len(data),room)] or \
           [encode_frame(op,header)]
def load_weight_frames(addr,data):
    frames=[]
    for i in range(0,len(data),MAX_PAYLOAD-8):
        frames.append(encode_frame(OPS["LOAD_MODEL"],
                      struct.pack("<I",addr+i)+struct.pack("<I",min(MAX_PAYLOAD-8,len(data)-i))
                      +data[i:i+MAX_PAYLOAD-8]))
    return frames
def token_payload(session,token,flags=0,epoch=0):
    # 12-byte board_ctrl layout: [session][token32][flags][epoch16][pad]
    return struct.pack("<BIBHi",session,token,flags,epoch,0)[:12].ljust(12,b"\0")
