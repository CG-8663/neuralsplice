import pytest

from xkv import costmodel, wire
from xkv.costmodel import LINKS, Link, simulate


def _llama31_8b(fmt: wire.TensorFormat, n_tokens: int) -> wire.Descriptor:
    return wire.Descriptor("llama-3.1-8b", 32, 8, 128, 128, "split_half", 5e5, n_tokens, 0, fmt, fmt)


def test_link_payload_rates():
    assert LINKS["1GbE"].payload_rate_bps == pytest.approx(1e9 * 1448 / 1538)
    assert LINKS["10GbE"].payload_rate_bps == pytest.approx(1e10 * 8948 / 9038)
    assert LINKS["100GbE-RoCE"].payload_rate_bps == pytest.approx(1e11 * 4096 / 4178)


def test_bf16_llama31_8b_16k_is_128_kib_per_token_plus_framing():
    desc = _llama31_8b(wire.TensorFormat("bf16"), 16384)
    per_layer = costmodel.layer_bytes(desc, 16384, 1024)
    assert per_layer == 2 * 16 * (wire.FRAME.size + wire.CHUNK.size + 8 * 1024 * 128 * 2)
    assert 32 * (per_layer - 2 * 16 * 40) == 16384 * 128 * 1024


def test_q8_0_is_17_over_32_of_bf16_payload():
    n = 4096
    bf16 = wire.payload_bytes(wire.TensorFormat("bf16"), 8, n, 128)
    q8 = wire.payload_bytes(wire.TensorFormat("q8_0"), 8, n, 128)
    assert q8 * 32 == bf16 * 17


def test_streaming_hides_transfer_when_the_link_outruns_prefill():
    link = Link("ideal", 8e9, 1, 0, 1e-3)  # 1 GB/s payload
    t = simulate([0.010] * 4, [5_000_000] * 4, link)  # 5 ms on the wire per 10 ms layer
    assert t.prefill_done_s == pytest.approx(0.040)
    assert t.exposed_s == pytest.approx(0.005 + 0.001)
    assert t.serial_s == pytest.approx(0.040 + 0.020 + 0.001)


def test_streaming_is_link_bound_when_the_link_is_slower():
    link = Link("ideal", 8e9, 1, 0, 0.0)
    t = simulate([0.010] * 4, [20_000_000] * 4, link)  # 20 ms per layer on the wire
    assert t.last_byte_s == pytest.approx(0.010 + 4 * 0.020)
    assert t.exposed_s == pytest.approx(0.050)


def test_stream_bytes_matches_a_written_stream():
    import numpy as np

    from xkv.tensor import encode

    fmt = wire.TensorFormat("f16")
    desc = wire.Descriptor("t", 2, 2, 64, 64, "split_half", 1e4, 10, 0, fmt, fmt)
    out: list[bytes] = []
    w = wire.Writer(wire.collect(out), desc)
    w.tokens(np.arange(10))
    rng = np.random.default_rng(11)
    for layer in range(2):
        w.layer(
            layer, encode(rng.standard_normal((2, 10, 64)), "f16"), encode(rng.standard_normal((2, 10, 64)), "f16"), 4
        )
    w.end()
    assert sum(map(len, out)) == costmodel.stream_bytes(desc, 4)
