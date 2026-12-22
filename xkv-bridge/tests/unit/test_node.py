import json
import socket

import numpy as np
import pytest
from conftest import EchoDecoder, L, S

from xkv import costmodel, node
from xkv.tensor import Q8_0, encode


@pytest.mark.parametrize(
    ("extra", "want"),
    [({}, 128), ({"head_dim": 128, "hidden_size": 2560, "num_attention_heads": 32}, 128)],
)
def test_config_prefers_the_declared_head_dim(tmp_path, extra, want):
    cfg = {"num_hidden_layers": 36, "num_key_value_heads": 8, "rope_theta": 1e6, "hidden_size": 1536}
    cfg |= {"num_attention_heads": 12} | extra
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg))
    assert node.model_config(str(path))["head_dim"] == want


def test_shared_kv_model_config_is_fail_closed(tmp_path):
    cfg = {"num_hidden_layers": 40, "num_key_value_heads": 1, "rope_theta": 10000.0,
           "hidden_size": 5120, "num_attention_heads": 64,
           "text_config": {"model_type": "deepseek_v41", "num_hidden_layers": 40,
                           "kv_source_layer_ids": [2, 8, 14, 20],
                           "compress_ratios": [0, 0] + [2] * 18 + [1] * 20}}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="shared-KV"):
        node.model_config(str(path))


def test_client_split_keeps_the_sum_on_the_client_span():
    split = node.client_split(0.0, 0.010, {"prefill_ms": 1.0, "export_ms": 2.0, "parse_ms": 0.5})
    assert split["clocks_consistent"] is True
    assert split["pfast_s"] + split["export_s"] + split["wire_s"] == pytest.approx(0.010)


def test_client_split_does_not_trust_a_producer_clock_past_the_client_wall():
    split = node.client_split(0.0, 0.0001, {"prefill_ms": 1.5, "export_ms": 0.5, "parse_ms": 0.0})
    assert split["clocks_consistent"] is False


def test_fetch_with_a_proof_does_not_return_an_unbound_pair(prefill_node):
    from xkv.admit import AdmissionError

    _, addr = prefill_node
    proof = {
        "pair": {
            "prefill_model_id": "other",
            "decode_model_id": "echo",
            "prefill_weight": {"scheme": "float", "type": "BF16", "content_hash": "ab" * 32},
            "decode_weight": {"scheme": "float", "type": "BF16", "content_hash": "ab" * 32},
            "state_abi": {
                "n_layer": 2, "n_head_kv": 2, "head_dim": 32, "head_dim_v": 32,
                "rope_style": "split_half", "k_encoding": "f16", "v_encoding": "f16",
                "state_shapes": {},
            },
        },
        "verification": {
            "weight_identity": "label", "tokens_equal": True, "state_equal": True,
            "recurrent_equal": True, "continuation_equal": True, "layout": "identity",
            "requantized": False, "kl_tolerance": 0,
        },
        "measured": {
            "source": "live-client", "prompt_lo": 1, "prompt_hi": 8,
            "pfast_s": 0, "export_s": 0, "wire_s": 0, "import_s": 0, "dfast_s": 0,
            "queue_s": 0, "overlap_s": 0, "ta_s": 1, "tb_s": 1,
        },
    }
    with pytest.raises(AdmissionError, match="unverified pair"):
        node.fetch(addr, [5, 6, 7, 8, 9], proof=proof, decode_weight_hash="ab" * 32)


def test_until_token_removes_only_the_decode_steps_after_token_k():
    steps = [0.05e3, 0.02e3, 0.03e3]  # ms: steps 0, 1, 2 produce tokens 1, 2, 3
    assert node.until_token(10.0, 12.0, steps, 0) == pytest.approx(2.0 - 0.10)
    assert node.until_token(10.0, 12.0, steps, 1) == pytest.approx(2.0 - 0.05)
    assert node.until_token(10.0, 12.0, [], 0) == pytest.approx(2.0)


def test_remote_accounts_for_fetch_work_outside_the_socket_span(prefill_node, monkeypatch):
    _, addr = prefill_node
    prompt = [11, 12, 13, 14, 15]
    seq, _ = node.fetch(addr, prompt)
    seq.client_timing = node.client_split(10.1, 10.3, {
        "prefill_ms": 1.0, "export_ms": 2.0, "parse_ms": 0.5,
    })
    monkeypatch.setattr(node, "fetch", lambda *_args, **_kwargs: (seq, 10.2))
    clock = iter([10.0, 10.5, 10.8])
    monkeypatch.setattr(node.time, "perf_counter", lambda: next(clock))
    live = node.run_remote(EchoDecoder(), addr, prompt, 2)["timings"]["client"]
    total = sum(live[key] for key in ("pfast_s", "export_s", "wire_s", "import_s", "dfast_s"))
    assert total == pytest.approx(live["client_e2e_s"])
    assert live["import_s"] == pytest.approx(0.598)
    assert live["clocks_consistent"] is True


@pytest.mark.parametrize("n_gen", [1, 4])
def test_remote_run_receives_the_prefill_nodes_kv_exactly(prefill_node, n_gen):
    engine, addr = prefill_node
    dec = EchoDecoder()
    prompt = [11, 12, 13, 14, 15]
    out = node.run_remote(dec, addr, prompt, n_gen)
    assert engine.requests == [prompt]
    (seq,) = dec.seqs
    assert seq.desc.n_tokens == S and seq.desc.next_token == 7 and seq.tokens.tolist() == prompt
    for got, want in zip(seq.k + seq.v, engine.k + engine.v, strict=True):
        assert np.array_equal(got.decode(), want)
    assert out["tokens"] == [7] + [len(seq.k)] * (n_gen - 1)
    assert out["kv_bytes"] == costmodel.stream_bytes(seq.desc, node.CHUNK_TOKENS)
    t = out["timings"]
    assert 0 < t["ttft_s"] <= t["kv_s"] <= t["total_s"]
    assert t["prefill_node"]["prefill_ms"] == 1.5 and t["engine"] == {"load_ms": 0.25}
    assert (t["ready_s"] is None) == (n_gen == 1)


@pytest.mark.parametrize("prefill_node", [{"encoding": Q8_0}, {"encoding": Q8_0, "rot": (32, 16)}], indirect=True)
def test_q8_0_kv_crosses_with_its_blocks_and_rotations_unchanged(prefill_node):
    """llama.cpp rotates K and V of a quantized cache by different Hadamard sizes."""
    engine, addr = prefill_node
    dec = EchoDecoder()
    out = node.run_remote(dec, addr, [1, 2, 3, 4, 5], 2)
    (seq,) = dec.seqs
    assert (seq.desc.k.encoding, seq.desc.v.encoding) == (Q8_0, Q8_0)
    assert (seq.desc.k.hadamard, seq.desc.v.hadamard) == engine.rot
    for got, x, r in zip(seq.k + seq.v, engine.k + engine.v, [engine.rot[0]] * L + [engine.rot[1]] * L, strict=True):
        want = encode(x, Q8_0, hadamard=r)
        assert np.array_equal(got.data["d"], want.data["d"]) and np.array_equal(got.data["qs"], want.data["qs"])
    assert out["kv_bytes"] == costmodel.stream_bytes(seq.desc, node.CHUNK_TOKENS)


def test_prefill_node_survives_a_client_that_drops_mid_request(prefill_node):
    engine, addr = prefill_node
    with socket.create_connection(addr) as s:
        s.sendall(node.REQUEST.pack(S, 64) + b"\x01\x00")
    out = node.run_remote(EchoDecoder(), addr, [1, 2, 3, 4, 5], 2)
    assert out["tokens"][0] == 7 and engine.requests == [[1, 2, 3, 4, 5]]


@pytest.mark.parametrize(("n", "chunk"), [(node.MAX_TOKENS + 1, 64), (5, 0), (2**32 - 1, 64)])
def test_prefill_node_refuses_oversized_or_zero_chunk_requests_and_keeps_serving(prefill_node, n, chunk):
    engine, addr = prefill_node
    with socket.create_connection(addr) as s:
        s.sendall(node.REQUEST.pack(n, chunk))
        assert s.recv(1) == b""  # closed before reading any token ids
    out = node.run_remote(EchoDecoder(), addr, [1, 2, 3, 4, 5], 2)
    assert out["tokens"][0] == 7 and engine.requests == [[1, 2, 3, 4, 5]]


def test_prefill_node_without_a_readable_config_refuses_connections_instead_of_hanging(tmp_path):
    listener = socket.create_server(("127.0.0.1", 0))
    addr = listener.getsockname()
    with pytest.raises(FileNotFoundError):
        node.serve_prefill(None, str(tmp_path / "missing.json"), listener)
    with pytest.raises(ConnectionRefusedError):
        socket.create_connection(addr, timeout=5)


def test_reply_without_a_descriptor_is_a_prefill_error(prefill_node, monkeypatch):
    _, addr = prefill_node
    real = node.transport.receive
    monkeypatch.setattr(node.transport, "receive", lambda sock, on_descriptor, **kwargs: real(sock, **kwargs))
    with pytest.raises(node.PrefillError, match="no descriptor"):
        node.run_remote(EchoDecoder(), addr, [1, 2, 3, 4, 5], 2)


def test_local_run_reports_prefill_as_ttft():
    out = node.run_local(EchoDecoder(), [1, 2, 3], 3)
    t = out["timings"]
    assert out["tokens"] == [3, 3, 3]
    assert t["ttft_s"] == pytest.approx(t["total_s"] - 0.004)
    assert t["ready_s"] == pytest.approx(t["total_s"] - 0.002)


@pytest.mark.parametrize("prefill_node", [{"encoding": Q8_0, "rot": (32, 16)}], indirect=True)
def test_llama_reimport_preserves_distinct_q8_rotations(prefill_node, tmp_path):
    from pathlib import Path

    from xkv.engines import ggml_state
    from xkv.engines.llama_serve import LlamaServe

    engine, addr = prefill_node

    class CaptureImport(LlamaServe):
        def __init__(self):
            self.state = str(tmp_path / "import.state")

        def _call(self, op, tokens=(), first=0, n_gen=0):
            state = ggml_state.parse(Path(self.state).read_bytes(), 2, 32)
            assert state.seq_id == 0 and not state.v_trans
            assert (state.n_rot_k, state.n_rot_v) == engine.rot
            return {"tokens": [first], "margins": [], "step_ms": [], "import_ms": 0}

    assert node.run_remote(CaptureImport(), addr, [1, 2, 3, 4, 5], 1)["tokens"] == [7]


def test_llama_reimport_rejects_unrepresentable_per_layer_rotation(prefill_node, tmp_path):
    from xkv.engines.llama_serve import LlamaServe

    _, addr = prefill_node
    seq, _ = node.fetch(addr, [1, 2, 3, 4, 5])
    seq.k[-1].hadamard = 32

    class NoImport(LlamaServe):
        def __init__(self):
            self.state = str(tmp_path / "import.state")

        def _call(self, *args, **kwargs):
            pytest.fail("rotations collapsed into one global header")

    with pytest.raises(ValueError, match="rotation"):
        NoImport().remote(seq, 1)


def test_llama_state_uses_private_tempdir_without_shm(tmp_path, monkeypatch):
    import sys
    from pathlib import Path

    from xkv.engines.llama_serve import LlamaServe

    monkeypatch.setattr(sys, "platform", "darwin")
    engine = LlamaServe("/usr/bin/true", str(tmp_path / "unused.gguf"))
    try:
        path = Path(engine.state)
        path.write_bytes(b"private sequence state")
        assert path.parent.stat().st_mode & 0o077 == 0
    finally:
        engine.close()
    assert not path.exists()


def test_linux_export_is_request_owned_shared_mapping(tmp_path):
    import mmap
    import os
    from pathlib import Path

    from xkv.engines.llama_serve import LlamaServe

    if not hasattr(os, "memfd_create") or not Path("/proc/self/fd").exists():
        pytest.skip("Linux anonymous state transport")
    worker = tmp_path / "worker"
    worker.write_text('''#!/usr/bin/env python3
import json, struct, sys
src = sys.stdin.buffer
while header := src.read(20):
    op, _, _, count, size = struct.unpack("<5I", header)
    ids = src.read(4 * count)
    path = src.read(size).decode()
    with open(path, "wb") as out:
        out.write(ids)
    print(json.dumps({"state_bytes": len(ids), "path": path}), flush=True)
''')
    worker.chmod(0o700)
    engine = LlamaServe(str(worker), str(tmp_path / "unused.gguf"))
    try:
        info, a = engine.prefill([1, 2])
        _, b = engine.prefill([3])
        assert isinstance(a, mmap.mmap) and not Path(info["path"]).exists()
        assert a[:] == np.array([1, 2], "<u4").tobytes() and b[:] == np.array([3], "<u4").tobytes()
        a.close()
        b.close()
    finally:
        engine.close()
