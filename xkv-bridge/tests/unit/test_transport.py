import socket
import threading
from dataclasses import replace

import numpy as np
import pytest

from xkv import costmodel, transport, wire
from xkv.tensor import BF16, F8E4M3, Q8_0, encode, q8_0_to_mlx_affine

H, S, D, L = 2, 40, 64, 4
WAIT_S = 30  # a deadlock bound, never a delay: every wait below ends on an event


def _desc(fmt):
    return wire.Descriptor("t", L, H, D, D, "split_half", 1e4, S, 0, fmt, fmt)


def _layers(enc, **kw):
    rng = np.random.default_rng(5)

    def one():
        return encode(rng.standard_normal((H, S, D)), enc, **kw)

    return [(one(), one()) for _ in range(L)]


CASES = {
    "bf16": (wire.TensorFormat(BF16), lambda: _layers(BF16)),
    "f8": (wire.TensorFormat(F8E4M3), lambda: _layers(F8E4M3, scale=np.array([0.5, 4.0]))),
    "q8_0": (wire.TensorFormat(Q8_0), lambda: _layers(Q8_0)),
    "mlx-affine8": (
        wire.TensorFormat("mlx_affine", group_size=32, bits=8, scale_dtype="f32"),
        lambda: [(q8_0_to_mlx_affine(k), q8_0_to_mlx_affine(v)) for k, v in _layers(Q8_0)],
    ),
}


def _receive_in_thread(sock, on_layer=None, on_descriptor=None, prefix_cache=None):
    box: dict = {}

    def run():
        try:
            box["seq"] = transport.receive(sock, on_layer, on_descriptor, prefix_cache=prefix_cache)
        except Exception as e:
            box["error"] = e

    t = threading.Thread(target=run)
    t.start()
    return t, box


@pytest.mark.parametrize("end", [21, S])
def test_prefix_tail_cost_matches_actual_transmission(end):
    fmt, make = CASES["q8_0"]
    layers, cache = make(), {}
    for hit in (False, True):
        desc = replace(_desc(fmt), prefix_hash="shared", tail_offset_tokens=end, extra={"prefix_hit": hit})
        a, b = socket.socketpair()
        with a, b:
            t, box = _receive_in_thread(b, prefix_cache=cache)
            sent = transport.send(a, desc, np.arange(S), layers, 16)
            t.join(WAIT_S)
        assert sent == costmodel.stream_bytes(desc, 16)
        np.testing.assert_array_equal(box["seq"].v[-1].decode(), layers[-1][1].decode())


@pytest.mark.parametrize("name", list(CASES))
def test_socket_roundtrip_is_byte_exact_and_reports_layers_in_order(name):
    fmt, make = CASES[name]
    layers = make()
    a, b = socket.socketpair()
    seen = []
    t, box = _receive_in_thread(b, lambda i, k, v: seen.append(i))
    sent = transport.send(a, _desc(fmt), np.arange(S), iter(layers), tokens_per_chunk=16)
    t.join(WAIT_S)
    a.close()
    b.close()
    frames: list[bytes] = []
    w = wire.Writer(wire.collect(frames), _desc(fmt))
    w.tokens(np.arange(S))
    for i, (k, v) in enumerate(layers):
        w.layer(i, k, v, 16)
    w.end()
    assert sent == len(b"".join(frames))
    seq = box["seq"]
    assert seen == list(range(L)) and seq.tokens.tolist() == list(range(S))
    for (k, v), rk, rv in zip(layers, seq.k, seq.v, strict=True):
        assert np.array_equal(k.decode(), rk.decode()) and np.array_equal(v.decode(), rv.decode())


def test_a_corrupt_chunk_is_named_and_its_layer_is_never_delivered():
    fmt, make = CASES["bf16"]
    frames: list[bytes] = []
    w = wire.Writer(wire.collect(frames), _desc(fmt))
    for i, (k, v) in enumerate(make()):
        w.layer(i, k, v, tokens_per_chunk=16)  # frame 0 is the descriptor, then 6 per layer: layer 1 is frames 7-12
    w.end()
    bad = bytearray(frames[9])
    bad[-1] ^= 0x01
    frames[9] = bytes(bad)
    a, b = socket.socketpair()
    seen = []
    t, box = _receive_in_thread(b, lambda i, k, v: seen.append(i))
    a.sendall(b"".join(frames))
    t.join(WAIT_S)
    a.close()
    b.close()
    assert str(box["error"]) == "corrupt XKV frame 9"
    assert seen == [0]
    assert not [x for x in threading.enumerate() if x.name.startswith("xkv-verify")]


def test_layer_is_delivered_before_the_next_one_is_produced():
    """Each layer must reach the receiver while the producer still holds the next one."""
    fmt, make = CASES["bf16"]
    layers = make()
    delivered = [threading.Event() for _ in range(L)]
    a, b = socket.socketpair()
    t, box = _receive_in_thread(b, lambda i, k, v: delivered[i].set())

    def producer():
        for i, kv in enumerate(layers):
            if i:
                assert delivered[i - 1].wait(WAIT_S), f"layer {i - 1} was not delivered before layer {i}"
            yield kv

    transport.send(a, _desc(fmt), [], producer(), tokens_per_chunk=8)
    t.join(WAIT_S)
    a.close()
    b.close()
    assert "seq" in box


def test_producer_failure_sends_no_end_and_reraises():
    fmt, make = CASES["q8_0"]
    layers = make()

    def producer():
        yield layers[0]
        raise RuntimeError("export failed")

    a, b = socket.socketpair()
    t, box = _receive_in_thread(b)
    with pytest.raises(RuntimeError, match="export failed"):
        transport.send(a, _desc(fmt), [], producer(), tokens_per_chunk=8)
    a.close()
    t.join(WAIT_S)
    b.close()
    assert "truncated" in str(box["error"])


def test_closed_receiver_fails_the_sender_without_hanging():
    fmt, make = CASES["bf16"]
    a, b = socket.socketpair()
    b.close()
    with pytest.raises(OSError):
        transport.send(a, _desc(fmt), [], iter(make() * 8), tokens_per_chunk=8, depth=1)
    a.close()


def test_receiver_refuses_a_huge_length_before_allocating():
    a, b = socket.socketpair()
    a.sendall(wire.FRAME.pack(wire.MAGIC, wire.DESCRIPTOR, 0, 0, 0, 0, 1 << 40))
    with pytest.raises(ValueError, match="corrupt"):
        transport.receive(b)
    a.close()
    b.close()


def test_large_frames_survive_partial_sends():
    fmt = wire.TensorFormat(BF16)
    desc = wire.Descriptor("t", 1, 4, 128, 128, "split_half", 1e4, 4096, 0, fmt, fmt)
    rng = np.random.default_rng(6)
    k, v = (encode(rng.standard_normal((4, 4096, 128)), BF16) for _ in "kv")
    a, b = socket.socketpair()
    a.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
    t, box = _receive_in_thread(b)
    transport.send(a, desc, [], [(k, v)], tokens_per_chunk=3000)
    t.join(WAIT_S)
    a.close()
    b.close()
    assert np.array_equal(box["seq"].k[0].data["x"], k.data["x"])
    assert np.array_equal(box["seq"].v[0].data["x"], v.data["x"])


def test_a_chunk_frame_shorter_than_its_header_is_refused_before_reading_on():
    fmt, _ = CASES["bf16"]
    out: list[bytes] = []
    w = wire.Writer(wire.collect(out), _desc(fmt))
    w._frame(wire.CHUNK_FRAME)
    w.end()
    a, b = socket.socketpair()
    a.sendall(b"".join(out))
    with pytest.raises(ValueError, match="corrupt XKV frame 1"):
        transport.receive(b)
    with pytest.raises(ValueError, match="corrupt XKV frame 1"):
        wire.read(b"".join(out))
    a.close()
    b.close()


class _StalledSocket:
    """A socket whose sendmsg accepts nothing."""

    def sendmsg(self, buffers):
        return 0


def test_a_send_that_writes_zero_bytes_fails_instead_of_spinning():
    fmt, make = CASES["bf16"]
    with pytest.raises(ConnectionError):
        transport.send(_StalledSocket(), _desc(fmt), [], iter(make()), tokens_per_chunk=8)


def test_sender_stops_pulling_layers_once_the_writer_failed():
    fmt, make = CASES["bf16"]
    layers = make() * 2
    pulled = []

    def producer():
        for kv in layers:
            pulled.append(1)
            yield kv

    a, b = socket.socketpair()
    b.close()
    with pytest.raises(OSError):
        transport.send(a, _desc(fmt), [], producer(), tokens_per_chunk=8, depth=1)
    a.close()
    assert len(pulled) <= 2


class _Unopenable:
    def __iter__(self):
        raise RuntimeError("no layers")


def test_an_iterable_that_cannot_open_leaves_no_writer_thread():
    fmt, _ = CASES["bf16"]
    a, b = socket.socketpair()
    with pytest.raises(RuntimeError, match="no layers"):
        transport.send(a, _desc(fmt), [], _Unopenable(), tokens_per_chunk=8)
    a.close()
    b.close()
    assert not [t for t in threading.enumerate() if t.name.startswith(("xkv-send", "xkv-frame", "xkv-crc"))]


def test_descriptor_callback_fires_once_before_any_layer():
    fmt, make = CASES["f8"]
    a, b = socket.socketpair()
    events: list = []
    t, box = _receive_in_thread(b, lambda i, k, v: events.append(i), lambda d: events.append(d))
    desc = _desc(fmt)
    transport.send(a, desc, np.arange(S), iter(make()), tokens_per_chunk=16)
    t.join(WAIT_S)
    a.close()
    b.close()
    assert "seq" in box
    assert events == [desc, *range(L)]
