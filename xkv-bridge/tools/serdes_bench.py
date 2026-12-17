#!/usr/bin/env python3
"""CPU-only serialization profile of the XKV bridge (no GPU, no network, no other host).

Times every per-byte stage between a llama.cpp sequence-state blob and a decoded KV
on the far side, on a synthetic state of a real model's shape, and prints each
stage as MB/s of state bytes next to the host's raw memcpy and crc32 rates.

    parse     llama state blob -> EncodedTensors          (sender, after the engine dump)
    frame     tensors -> CHUNK frames incl. CRC32          (sender, wire.Writer)
    receive   frames -> verified tensors                   (receiver, wire.Reader via transport)
    emit      tensors -> llama state blob                  (receiver, before the engine load)

A stage far below the memcpy rate is CPU-bound serialization, not the wire.
Output is one JSON object on stdout; progress goes to stderr.
"""

from __future__ import annotations

import argparse
import json
import socket
import sys
import threading
import time
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from xkv import transport, wire
from xkv.engines import ggml_state
from xkv.tensor import F16, EncodedTensor

CHUNK_TOKENS = 1024


def synth_state(n_layer: int, h: int, d: int, s: int, v_trans: bool) -> ggml_state.GgmlSeqState:
    """Random f16 KV in the shape and layout llama.cpp serialises (HF dim order, no cell ext)."""
    rng = np.random.default_rng(7)

    def tensor() -> EncodedTensor:
        x = rng.standard_normal((h, s, d), dtype=np.float32).astype("<f2")
        return EncodedTensor(F16, (h, s, d), "hf", d, {"x": x})

    ks = [tensor() for _ in range(n_layer)]
    vs = [tensor() for _ in range(n_layer)]
    return ggml_state.GgmlSeqState(0, np.arange(s, dtype=np.int32), v_trans, d, d, ks, vs, None, [])


def timings(fn, repeats: int) -> tuple[float, float]:
    """(cold, best): the first call pays first-touch page faults on fresh memory; later calls reuse it."""
    runs = []
    for _ in range(repeats):
        t = time.perf_counter()
        fn()
        runs.append(time.perf_counter() - t)
    return runs[0], min(runs)


def best_of(fn, repeats: int) -> float:
    return timings(fn, repeats)[1]


def ceilings(n_bytes: int, repeats: int) -> dict:
    src = np.random.default_rng(1).integers(0, 255, n_bytes, dtype=np.uint8)
    dst = np.empty_like(src)
    mv = memoryview(src.data)
    return {
        "memcpy_MBps": n_bytes / best_of(lambda: np.copyto(dst, src), repeats) / 1e6,
        "crc32_MBps": n_bytes / best_of(lambda: zlib.crc32(mv), repeats) / 1e6,
    }


def frame_all(desc: wire.Descriptor, st: ggml_state.GgmlSeqState) -> int:
    n = 0

    def sink(parts):
        nonlocal n
        n += sum(memoryview(p).nbytes for p in parts)

    w = wire.Writer(sink, desc)
    w.tokens(np.arange(desc.n_tokens))
    for i, (k, v) in enumerate(zip(st.k, st.v, strict=True)):
        w.layer(i, k, v, CHUNK_TOKENS)
    w.end()
    return n


def framed_bytes(desc: wire.Descriptor, st: ggml_state.GgmlSeqState) -> bytes:
    out: list = []
    w = wire.Writer(wire.collect(out), desc)
    w.tokens(np.arange(desc.n_tokens))
    for i, (k, v) in enumerate(zip(st.k, st.v, strict=True)):
        w.layer(i, k, v, CHUNK_TOKENS)
    w.end()
    return b"".join(out)


def socket_roundtrip(desc: wire.Descriptor, st: ggml_state.GgmlSeqState) -> float:
    a, b = socket.socketpair()
    box: dict = {}

    def run():
        box["seq"] = transport.receive(b)

    t = threading.Thread(target=run)
    t.start()
    t0 = time.perf_counter()
    transport.send(a, desc, np.arange(desc.n_tokens), zip(st.k, st.v, strict=True), CHUNK_TOKENS)
    t.join()
    dt = time.perf_counter() - t0
    a.close()
    b.close()
    return dt


def run(n_layer: int, h: int, d: int, s: int, v_trans: bool, repeats: int) -> dict:
    st = synth_state(n_layer, h, d, s, v_trans)
    blob = ggml_state.emit(st)
    n_bytes = len(blob)
    kfmt, vfmt = wire.format_of(st.k[0]), wire.format_of(st.v[0])  # as node._answer does
    desc = wire.Descriptor("bench", n_layer, h, d, d, "split_half", 1e4, s, 0, kfmt, vfmt)

    rt = [socket_roundtrip(desc, st) for _ in range(repeats)]
    framed = framed_bytes(desc, st)
    stages = {
        "parse": timings(lambda: ggml_state.parse(blob, h, d), repeats),
        "emit": timings(lambda: ggml_state.emit(st), repeats),
        "frame_crc": timings(lambda: frame_all(desc, st), repeats),
        "wire_read": timings(lambda: wire.read(framed), repeats),
        "socketpair_send_receive": (rt[0], min(rt)),
    }
    out = {
        k: {
            "cold_MBps": round(n_bytes / cold / 1e6, 1),
            "warm_MBps": round(n_bytes / warm / 1e6, 1),
            "cold_s": round(cold, 3),
            "warm_s": round(warm, 3),
        }
        for k, (cold, warm) in stages.items()
    }
    return {
        "shape": {"n_layer": n_layer, "n_head_kv": h, "head_dim": d, "n_tokens": s, "v_trans": v_trans},
        "state_MB": round(n_bytes / 1e6, 1),
        "ceilings": {k: round(v, 1) for k, v in ceilings(n_bytes, repeats).items()},
        "stages": out,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    p.add_argument("--layers", type=int, default=8)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--head-dim", type=int, default=128)
    p.add_argument("--tokens", type=int, default=16384)
    p.add_argument("--repeats", type=int, default=3)
    a = p.parse_args()
    res = []
    for vt in (False, True):
        print(f"v_trans={vt} ...", file=sys.stderr)
        res.append(run(a.layers, a.heads, a.head_dim, a.tokens, vt, a.repeats))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
