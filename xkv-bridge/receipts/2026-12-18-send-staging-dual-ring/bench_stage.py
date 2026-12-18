"""Staged vs per-frame send over the Llama-3.1-8B bench shape (512 MiB stream)."""
import json, socket, sys, threading, time
import numpy as np
from xkv import rope, transport, wire
from xkv.tensor import BF16, EncodedTensor

L, H, D, T = 32, 8, 128, 4096
FMT = wire.TensorFormat(BF16)
DESC = wire.Descriptor("Llama-3.1-8B-shape", L, H, D, D, "split_half", 5e5, T, 0, FMT, FMT)
rng = np.random.default_rng(0)

def layers_bf16():
    out = []
    for _ in range(L):
        out.append(tuple(
            EncodedTensor(BF16, x.shape, rope.HF, 0, {"x": x})
            for x in (rng.standard_normal((H, T, D), dtype=np.float32).astype("<f2") for _ in "kv")
        ))
    return out

class CountingSocket:
    def __init__(self): self.calls, self.bytes = 0, 0
    def sendmsg(self, buffers):
        data = b"".join(bytes(v) for v in buffers)
        self.calls += 1; self.bytes += len(data); return len(data)

def calls(tpc, stage_frames):
    saved = transport.STAGE_FRAMES
    transport.STAGE_FRAMES = stage_frames
    try:
        s = CountingSocket()
        transport.send(s, DESC, np.arange(T, dtype="<u4"), iter(layers_bf16()), tpc)
        return {"send_calls": s.calls, "bytes": s.bytes}
    finally:
        transport.STAGE_FRAMES = saved

def loopback(tpc):
    a, b = socket.socketpair()
    box = {}
    def rx():
        try: box["seq"] = transport.receive(b)
        except Exception as e: box["err"] = e
    rt = threading.Thread(target=rx); rt.start()
    t0 = time.perf_counter()
    sent = transport.send(a, DESC, np.arange(T, dtype="<u4"), iter(layers_bf16()), tpc)
    dt = time.perf_counter() - t0
    rt.join(30)
    a.close(); b.close()
    assert "err" not in box and "seq" in box, box.get("err")
    return {"s": round(dt, 4), "bytes": sent, "gbit_s": round(sent * 8 / dt / 1e9, 2)}

if sys.argv[1] == "calls":
    frames = {"tpc16": 259, "tpc1024": 259}
    print(json.dumps({
        "chunk_32k_staged_b16": calls(16, 16),
        "chunk_32k_per_frame": calls(16, 1),
        "chunk_2m_staged_b16": calls(1024, 16),
    }))
else:
    rows = sorted((loopback(1024) for _ in range(5)), key=lambda r: r["s"])
    print(json.dumps({"loopback_2m_chunks_median": rows[2], "min": rows[0]}))
