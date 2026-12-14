"""Measure XKV over TCP and set the numbers against the 10GbE and 100GbE ceilings.

usage: PYTHONPATH=xkv-bridge python xkv-bridge/tools/transport_bench.py loopback
       PYTHONPATH=xkv-bridge python xkv-bridge/tools/transport_bench.py recv PORT
       PYTHONPATH=xkv-bridge python xkv-bridge/tools/transport_bench.py send HOST PORT

Stream: Llama-3.1-8B shape (32 layers, 8 KV heads, D 128), 4096 tokens, bf16,
1024-token chunks: 512 MiB. The receiver acknowledges each run after it holds
the whole stream, so every time is from the first sent byte to the full receipt.
Each run repeats REPEAT times; the receipt gives the median and the fastest.

Runs, one TCP connection each:
  raw         the stream's bytes, read and discarded: the socket's own ceiling.
  xkv         transport.send / transport.receive of ready bf16 layers.
  serial      convert every layer f32 -> bf16 first, then send.
  pipelined   convert layer l + 1 while layer l is on the wire.
The f32 -> bf16 conversion is the per-layer producer work; costmodel.simulate
predicts the pipelined time from its measured duration and the measured xkv rate.
Prints one JSON receipt.
"""

import json
import multiprocessing as mp
import socket
import sys
import time
import zlib

import numpy as np

from xkv import codecs, costmodel, rope, transport, wire
from xkv.tensor import BF16, EncodedTensor

L, H, D, T, CHUNK, REPEAT = 32, 8, 128, 4096, 1024, 5
RUNS = ("raw", "xkv", "serial", "pipelined")
FMT = wire.TensorFormat(BF16)
DESC = wire.Descriptor("Llama-3.1-8B-shape", L, H, D, D, "split_half", 5e5, T, 0, FMT, FMT)


def _bf16(bits: np.ndarray) -> EncodedTensor:
    return EncodedTensor(BF16, bits.shape, rope.HF, 0, {"x": bits})


def _source():
    rng = np.random.default_rng(0)
    return [rng.standard_normal((H, T, D), dtype=np.float32) for _ in "kv"]


def _ack(conn) -> None:
    conn.sendall(b"k")


def _wait_ack(conn) -> None:
    if conn.recv(1) != b"k":
        raise RuntimeError("receiver closed without an ack")


def serve(listener: socket.socket) -> None:
    for run in RUNS * REPEAT:
        conn, _ = listener.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        if run == "raw":
            buf = memoryview(bytearray(1 << 22))
            while conn.recv_into(buf):
                pass
        else:
            transport.receive(conn)
        _ack(conn)
        conn.close()


def _connect(addr) -> socket.socket:
    s = socket.create_connection(addr)
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    return s


def _timed(addr, body) -> float:
    s = _connect(addr)
    t0 = time.perf_counter()
    body(s)
    _wait_ack(s)
    dt = time.perf_counter() - t0
    s.close()
    return dt


def _convert(src) -> tuple[EncodedTensor, EncodedTensor]:
    return _bf16(codecs.f32_to_bf16_bits(src[0])), _bf16(codecs.f32_to_bf16_bits(src[1]))


def bench(addr) -> dict:
    src = _source()
    ready = _convert(src)
    total = costmodel.stream_bytes(DESC, CHUNK)
    layer_wire = [costmodel.layer_bytes(DESC, T, CHUNK)] * L
    blob = b"".join(t.data["x"].tobytes() for t in ready)

    def raw(s):
        for _ in range(L):
            s.sendall(blob)
        s.shutdown(socket.SHUT_WR)

    def produce(log):
        for _ in range(L):
            t = time.perf_counter()
            kv = _convert(src)
            log.append(time.perf_counter() - t)
            yield kv

    times: dict[str, list[float]] = {run: [] for run in RUNS}
    crc_s, convert_s, predicted_s = [], [], []
    for _ in range(REPEAT):
        t0 = time.perf_counter()
        zlib.crc32(blob)
        crc_s.append(time.perf_counter() - t0)
        times["raw"].append(_timed(addr, raw))
        xkv_s = _timed(addr, lambda s: transport.send(s, DESC, np.arange(T), [ready] * L, CHUNK))
        times["xkv"].append(xkv_s)
        times["serial"].append(_timed(addr, lambda s: transport.send(s, DESC, np.arange(T), list(produce([])), CHUNK)))
        log: list[float] = []
        layers = produce(log)
        times["pipelined"].append(_timed(addr, lambda s, it=layers: transport.send(s, DESC, np.arange(T), it, CHUNK)))
        convert_s += log
        measured = costmodel.Link("measured xkv", total * 8 / xkv_s, 1, 0, 0.0)
        predicted_s.append(costmodel.simulate(log, layer_wire, measured).last_byte_s)

    gib = 2**30
    med = {run: float(np.median(ts)) for run, ts in times.items()}
    xkv_bps = total * 8 / med["xkv"]
    convert_layer_s = float(np.median(convert_s))
    out = {
        "stream_bytes": total,
        "repeat": REPEAT,
        "crc32_GiB_per_s_median": len(blob) / float(np.median(crc_s)) / gib,
        "GiB_per_s_median": {run: total / med[run] / gib for run in ("raw", "xkv")},
        "GiB_per_s_best": {run: total / min(times[run]) / gib for run in ("raw", "xkv")},
        "seconds": times,
        "convert_s_per_layer_median": convert_layer_s,
        "pipelined_predicted_s_median": float(np.median(predicted_s)),
        "links": {},
    }
    for key in ("10GbE", "100GbE"):
        link = costmodel.LINKS[key]
        tl = costmodel.simulate([convert_layer_s] * L, layer_wire, link)
        out["links"][key] = {
            "ceiling_GiB_per_s": link.payload_rate_bps / 8 / gib,
            "xkv_median_over_ceiling": xkv_bps / link.payload_rate_bps,
            "ceiling_transfer_s": link.transfer_s(total),
            "pipelined_exposed_s": tl.exposed_s,
            "serial_exposed_s": tl.serial_s - tl.prefill_done_s,
        }
    return out


def main() -> None:
    mode = sys.argv[1]
    if mode == "recv":
        listener = socket.create_server(("0.0.0.0", int(sys.argv[2])))
        serve(listener)
        return
    if mode == "send":
        print(json.dumps({"mode": mode, "peer": sys.argv[2], **bench((sys.argv[2], int(sys.argv[3])))}, indent=1))
        return
    listener = socket.create_server(("127.0.0.1", 0))
    child = mp.get_context("fork").Process(target=serve, args=(listener,))
    child.start()
    receipt = {"mode": mode, "peer": "127.0.0.1", **bench(listener.getsockname())}
    child.join()
    print(json.dumps(receipt, indent=1))


if __name__ == "__main__":
    main()
