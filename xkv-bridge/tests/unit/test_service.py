import http.client
import json
import socket
import threading
import time

import pytest
from conftest import EchoDecoder, prefill_server

from xkv import service, ssd_kv
from xkv.engines.mlx_decode import MlxDecoder
from xkv.tensor import F16, Q8_0


@pytest.fixture
def svc(request, prefill_node, tmp_path):
    # Transport tests. Production Service() refuses an unverified remote offload.
    # An indirect True keeps the shared prefix on disk (--prefix-spill).
    spill = ssd_kv.PrefixSpill(ssd_kv.BlockStore(str(tmp_path), 4096)) if getattr(request, "param", False) else None
    srv = service.Service(("127.0.0.1", 0), EchoDecoder(), "echo", allow_prefill=[prefill_node[1]],
                          require_admission=False, prefix_spill=spill)
    t = threading.Thread(target=srv.serve_forever)
    t.start()
    srv.serving_thread = t.ident
    yield srv
    srv.shutdown()
    srv.server_close()
    t.join(timeout=10)
    if spill is not None:
        spill.close()


def _on_disk(srv) -> bool:
    entries = [p for e in srv.prefix_cache.values() for p in e.values()]
    return len(entries) >= 1 and all(isinstance(p.layers, ssd_kv.SpilledLayers) for p in entries)


def _call(srv, method, path, body=None):
    conn = http.client.HTTPConnection(*srv.server_address, timeout=30)
    data = body if isinstance(body, bytes) or body is None else json.dumps(body).encode()
    conn.request(method, path, body=data, headers={"Content-Type": "application/json"})
    r = conn.getresponse()
    out = r.status, json.loads(r.read())
    conn.close()
    return out


@pytest.mark.parametrize("svc", [False, True], indirect=True)
def test_prefix_reuse_rejects_bad_digest_without_displacing_last_good_entry(svc, prefill_node, monkeypatch):
    from dataclasses import replace
    from xkv import transport

    _, (host, port) = prefill_node
    body = {"prompt": [1, 2, 3, 4, 5], "prefix_tokens": 4, "n_gen": 2, "prefill": f"{host}:{port}"}
    assert _call(svc, "POST", "/v1/decode", body)[0] == 200
    send = transport.send

    def corrupt(sock, desc, *args, **kwargs):
        return send(sock, replace(desc, prefix_hash="a" * 64), *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(transport, "send", corrupt)
        status, reply = _call(svc, "POST", "/v1/decode", {**body, "prefix_tokens": 3})
        assert status == 502 and "digest mismatch" in reply["error"]
    assert len(svc.engine.seqs) == 1
    assert _call(svc, "POST", "/v1/decode", body)[1]["timings"]["prefix_hit"] is True
    assert _on_disk(svc) is (svc.prefix_spill is not None)


def test_health_names_engine_and_model(svc):
    assert _call(svc, "GET", "/v1/health") == (200, {"engine": "echo", "model": "echo"})


HASH = "246826bfa93e7216843331994fa40d5b2ff28c7fb9baef84a2df8603720e0643"


def _pair(ta_s: float = 30.0) -> dict:
    weight = {"scheme": "float", "type": "BF16", "content_hash": HASH}
    return {
        "pair": {
            "prefill_model_id": "fake", "decode_model_id": "echo",
            "prefill_weight": weight, "decode_weight": weight,
            "state_abi": {
                "n_layer": 2, "n_head_kv": 2, "head_dim": 32, "head_dim_v": 32,
                "rope_style": "split_half", "k_encoding": "f16", "v_encoding": "f16",
                "state_shapes": {},
            },
        },
        "verification": {
            "weight_identity": "content-hash", "tokens_equal": True, "state_equal": True,
            "recurrent_equal": True, "continuation_equal": True, "layout": "identity",
            "requantized": False, "kl_tolerance": 0,
        },
        "measured": {
            "source": "live-client", "prompt_lo": 1, "prompt_hi": 32,
            "pfast_s": 0.01, "export_s": 0.01, "wire_s": 0.01, "import_s": 0.01,
            "dfast_s": 0.01, "queue_s": 0.0, "overlap_s": 0.0, "ta_s": ta_s, "tb_s": ta_s,
        },
    }


def test_a_matched_pair_is_admitted_and_a_losing_queue_is_not(tmp_path):
    engine = EchoDecoder()
    engine.weight_precision = {"scheme": "float", "type": "BF16", "content_hash": HASH}
    with prefill_server(tmp_path, prefill_ms=0.0, export_ms=0.0, weight_hash=HASH) as (prefill, addr):
        body = {"prompt": [1, 2, 3, 4, 5], "n_gen": 1, "prefill": f"{addr[0]}:{addr[1]}",
                "queue_s": 0, "overlap_s": 0}
        srv = service.Service(("127.0.0.1", 0), engine, "echo", allow_prefill=[addr], proofs=[_pair()])
        try:
            code, out = srv.decode(json.dumps(body).encode(), arrived=time.perf_counter())
            assert code == 200 and out["admission"]["admitted"] is True and out["tokens"] == [7]
            slow = {**body, "queue_s": 100}
            refused, denied = srv.decode(json.dumps(slow).encode(), arrived=time.perf_counter())
        finally:
            srv.server_close()
    assert refused == 409 and denied["admission"]["admitted"] is False and "tokens" not in denied
    assert prefill.requests == [[1, 2, 3, 4, 5]]


def test_remote_offload_without_a_proof_is_not_admitted(prefill_node):
    """Production default: a remote decode with no exact pair record is not released."""
    engine, (host, port) = prefill_node
    srv = service.Service(("127.0.0.1", 0), EchoDecoder(), "echo", allow_prefill=[(host, port)])
    t = threading.Thread(target=srv.serve_forever)
    t.start()
    try:
        code, out = _call(srv, "POST", "/v1/decode", {
            "prompt": [5, 6, 7, 8, 9], "n_gen": 2, "prefill": f"{host}:{port}",
            "queue_s": 0, "overlap_s": 0,
        })
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=10)
    assert code == 409 and out["admission"]["admitted"] is False
    assert "tokens" not in out
    assert engine.requests == []


def test_remote_decode_streams_from_the_named_prefill_node(svc, prefill_node):
    engine, (host, port) = prefill_node
    code, out = _call(svc, "POST", "/v1/decode", {"prompt": [5, 6, 7, 8, 9], "n_gen": 3, "prefill": f"{host}:{port}"})
    assert code == 200
    assert engine.requests == [[5, 6, 7, 8, 9]]
    assert out["path"] == "remote" and out["engine"] == "echo" and out["model"] == "echo"
    assert out["tokens"] == [7, 2, 2] and out["margins"] == [None, 1.0, 1.0]
    assert out["timings"]["prefill_node"]["export_ms"] == 0.5 and out["kv_bytes"] > 0


@pytest.mark.parametrize("svc", [False, True], indirect=True)
@pytest.mark.parametrize("prefill_node", [{"encoding": Q8_0}, {"encoding": F16}], indirect=True)
def test_prefix_reuse_checks_tokens_and_actual_kv(svc, prefill_node):
    import numpy as np

    engine, (host, port) = prefill_node
    body = {"prompt": [1, 2, 3, 4, 5], "prefix_tokens": 4, "n_gen": 3, "prefill": f"{host}:{port}"}

    def call(hit):
        status, out = _call(svc, "POST", "/v1/decode", body)
        assert status == 200 and out["tokens"] == [7, 2, 2]
        assert out["timings"]["prefix_hit"] is hit
        return out["kv_bytes"]

    full = call(False)
    body["prompt"][-1] = 8
    engine.v[-1][:, -1] += 2
    assert call(True) < full
    assert svc.engine.seqs[-1].tokens.tolist() == body["prompt"]
    for got, want in zip(svc.engine.seqs[-1].v, svc.engine.seqs[-2].v, strict=True):
        np.testing.assert_array_equal(got.decode()[:, :4], want.decode()[:, :4])
    assert not np.array_equal(svc.engine.seqs[-1].v[-1].decode(), svc.engine.seqs[-2].v[-1].decode())
    engine.k[0][:, 0] += 4
    call(False)
    body["prompt"][0] += 1
    call(False)
    body["prefix_tokens"] = 5
    call(True)  # a claim past the held prefix hits at the snapshot's whole length
    assert call(True) < full
    assert _on_disk(svc) is (svc.prefix_spill is not None)
    for n in (-1, True, 6):
        body["prefix_tokens"] = n
        assert _call(svc, "POST", "/v1/decode", body)[0] == 400


@pytest.mark.parametrize("prefill_node", [{"encoding": Q8_0}, {"encoding": F16}], indirect=True)
def test_mlx_replays_ambiguous_q8_stream_from_original_prompt(svc, prefill_node):
    engine, (host, port) = prefill_node

    class NearTie(EchoDecoder, MlxDecoder):
        def remote(self, seq, n_gen):
            out = super().remote(seq, n_gen)
            out["margins"][61] = 0.125
            out["tokens"][61] = 23163
            return out

    svc.engine = NearTie()
    req = {"prompt": [5, 6, 7, 8, 9], "n_gen": 128, "prefill": f"{host}:{port}"}
    code, out = _call(svc, "POST", "/v1/decode", req)
    assert code == 200
    if engine.encoding == Q8_0:
        assert out["tokens"] == [3] * 128
        assert out["timings"]["local_replay_at"] == 61
        assert out["timings"]["prefill_ms"] == 4.0
        assert out["kv_bytes"] > 0
    else:
        assert out["tokens"][61] == 23163
        assert "local_replay_at" not in out["timings"]


def test_mixed_layer_q8_still_guards_ambiguous_decode(svc, prefill_node, monkeypatch):
    from xkv import node, wire
    from xkv.tensor import encode

    _, (host, port) = prefill_node
    original = node.transport.send

    def mixed(sock, desc, tokens, layers, chunk, **kwargs):
        layers = list(layers)
        k, v = layers[-1]
        layers[-1] = (k, encode(v.decode(), Q8_0))
        desc.layer_formats.extend([wire.LayerFormats(), wire.LayerFormats(v=wire.TensorFormat(Q8_0))])
        return original(sock, desc, tokens, iter(layers), chunk, **kwargs)

    monkeypatch.setattr(node.transport, "send", mixed)
    svc.engine.q8_replay_margin = 1.0
    code, out = _call(svc, "POST", "/v1/decode", {"prompt": [5, 6, 7, 8, 9], "n_gen": 3, "prefill": f"{host}:{port}"})
    assert code == 200
    assert out["tokens"] == [3] * 3 and out["timings"]["local_replay_at"] == 1


def test_local_decode_when_no_prefill_node(svc):
    code, out = _call(svc, "POST", "/v1/decode", {"prompt": [1, 2], "n_gen": 2, "prefill": None})
    assert code == 200 and out["path"] == "local" and out["tokens"] == [3, 3]
    assert out["timings"]["prefill_ms"] == 4.0


def test_engine_runs_on_the_serving_thread(svc, prefill_node):
    _, (host, port) = prefill_node
    for prefill in (None, f"{host}:{port}", None):
        assert _call(svc, "POST", "/v1/decode", {"prompt": [1, 2, 3, 4, 5], "n_gen": 2, "prefill": prefill})[0] == 200
    assert svc.engine.threads == [svc.serving_thread] * 3


@pytest.mark.parametrize(
    "body",
    [
        b"not json",
        b"[1, 2]",
        {"prompt": [], "n_gen": 1},
        {"prompt": [1, -2], "n_gen": 1},
        {"prompt": [1, 2.0], "n_gen": 1},
        {"prompt": [1, True], "n_gen": 1},
        {"prompt": [1], "n_gen": 0},
        {"prompt": [1], "n_gen": "4"},
        {"prompt": [1], "n_gen": 1, "prefill": "nohost"},
        {"prompt": [1], "n_gen": 1, "prefill": "h:99999"},
        {"prompt": [1], "n_gen": 1, "prefill": 47620},
    ],
)
def test_bad_requests_get_400_and_a_reason(svc, body):
    code, out = _call(svc, "POST", "/v1/decode", body)
    assert code == 400 and out["error"]


def test_unreachable_prefill_node_is_502(svc):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        svc.allow_prefill = {("127.0.0.1", port)}
    code, out = _call(svc, "POST", "/v1/decode", {"prompt": [1], "n_gen": 1, "prefill": f"127.0.0.1:{port}"})
    assert code == 502 and f"127.0.0.1:{port}" in out["error"]


def test_prefill_reply_cut_short_is_502(svc):
    def half_reply(listener):
        conn, _ = listener.accept()
        with conn:
            conn.recv(64)
            conn.sendall(b"XKV")

    with socket.create_server(("127.0.0.1", 0)) as listener:
        t = threading.Thread(target=half_reply, args=(listener,))
        t.start()
        port = listener.getsockname()[1]
        svc.allow_prefill = {("127.0.0.1", port)}
        code, out = _call(svc, "POST", "/v1/decode", {"prompt": [1], "n_gen": 1, "prefill": f"127.0.0.1:{port}"})
        t.join(timeout=10)
    assert code == 502 and f"127.0.0.1:{port}" in out["error"]


def test_engine_failure_after_a_good_prefill_is_500(svc, prefill_node):
    _, (host, port) = prefill_node

    def no_space(seq, n_gen):
        raise OSError(28, "No space left on device")

    svc.engine.remote = no_space
    code, out = _call(svc, "POST", "/v1/decode", {"prompt": [1, 2, 3, 4, 5], "n_gen": 2, "prefill": f"{host}:{port}"})
    assert code == 500 and "No space left" in out["error"] and "prefill node" not in out["error"]


def test_unknown_path_is_404(svc):
    assert _call(svc, "POST", "/v1/other", {"prompt": [1], "n_gen": 1})[0] == 404


def test_decode_requires_explicit_prefill_destination(svc):
    code, _ = _call(svc, 'POST', '/v1/decode', {'prompt': [1], 'n_gen': 1, 'prefill': '127.0.0.1:1'})
    assert code == 403


def test_prefill_zero_frame_is_not_a_shutdown_command(prefill_node):
    from xkv import node
    _, addr = prefill_node
    with socket.create_connection(addr, timeout=2) as sock:
        sock.sendall(node.REQUEST.pack(0, 0))
    assert node.fetch(addr, [5, 6, 7, 8, 9])[0].tokens.tolist() == [5, 6, 7, 8, 9]
