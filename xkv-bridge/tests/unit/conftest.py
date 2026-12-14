"""Fakes for the prefill node and the decode engine: real sockets, no model."""

import json
import socket
import threading
from contextlib import contextmanager

import numpy as np
import pytest

from xkv import node
from xkv.engines import ggml_state
from xkv.tensor import F16, encode

L, H, S, D = 2, 2, 5, 32


def require_mlx():
    """An installed accelerator-only build can lack a usable device on this host."""
    try:
        mx = pytest.importorskip("mlx.core")
        pytest.importorskip("mlx_lm")
    except RuntimeError as error:
        if not any(reason in str(error) for reason in (
            "Honeykrisp Vulkan ICD JSON was not found", "GPU backend is unavailable"
        )):
            raise
        pytest.skip(str(error), allow_module_level=True)
    return mx


class FakePrefill:
    """Stands in for llama.cpp: a fixed state in one encoding (f16 by default), K and V
    Hadamard-rotated by rot (llama.cpp rotates quantized caches), and first token 7."""

    model_id = "fake"

    def __init__(self, seed: int, encoding: str = F16, rot: tuple[int, int] = (0, 0),
                 prefill_ms: float = 1.5, export_ms: float = 0.5, weight_hash: str = ""):
        rng = np.random.default_rng(seed)
        self.k = [rng.standard_normal((H, S, D)).astype(np.float16).astype(np.float32) for _ in range(L)]
        self.v = [rng.standard_normal((H, S, D)).astype(np.float16).astype(np.float32) for _ in range(L)]
        self.encoding, self.rot = encoding, rot
        self.prefill_ms, self.export_ms = prefill_ms, export_ms
        self.requests: list[list[int]] = []
        if weight_hash:
            self.weight_precision = {"scheme": "float", "type": "BF16", "content_hash": weight_hash}

    def prefill(self, tokens):
        self.requests.append(tokens.tolist())
        rk, rv = self.rot
        ks = [encode(x, self.encoding, hadamard=rk) for x in self.k]
        vs = [encode(x, self.encoding, hadamard=rv) for x in self.v]
        st = ggml_state.GgmlSeqState(0, np.arange(len(tokens), dtype=np.int32), False, *self.rot, ks, vs)
        return {"next": 7, "prefill_ms": self.prefill_ms, "export_ms": self.export_ms}, ggml_state.emit(st)


class EchoDecoder:
    """Remote: the prefill node's token, then the number of layers received. Local: token 3."""

    model_id = "echo"

    def __init__(self):
        self.seqs, self.threads = [], []

    def remote(self, seq, n_gen):
        self.seqs.append(seq)
        self.threads.append(threading.get_ident())
        return {
            "tokens": [seq.desc.next_token] + [len(seq.k)] * (n_gen - 1),
            "margins": [None] + [1.0] * (n_gen - 1),
            "step_ms": [2.0] * (n_gen - 1),
            "detail": {"load_ms": 0.25},
        }

    def local(self, prompt, n_gen):
        self.threads.append(threading.get_ident())
        return {"tokens": [3] * n_gen, "margins": [0.5] * n_gen, "step_ms": [2.0] * (n_gen - 1), "prefill_ms": 4.0}


@contextmanager
def prefill_server(tmp_path, seed: int = 21, **state):
    """A prefill node on a loopback port: yields (FakePrefill(seed, **state), (host, port)); stopped afterwards."""
    cfg = tmp_path / f"config-{seed}.json"  # one file per node: a node reads it on its own thread
    cfg.write_text(json.dumps({"num_hidden_layers": L, "num_key_value_heads": H, "head_dim": D, "rope_theta": 1e4,
                               "hidden_size": 64, "num_attention_heads": 4}))  # fmt: skip
    engine = FakePrefill(seed, **state)
    listener = socket.create_server(("127.0.0.1", 0))
    addr = listener.getsockname()
    stop = threading.Event()
    t = threading.Thread(target=node.serve_prefill, args=(engine, str(cfg), listener), kwargs={"stop_event": stop})
    t.start()
    try:
        yield engine, addr
    finally:
        stop.set()
    t.join(timeout=10)
    assert not t.is_alive()


@pytest.fixture
def prefill_node(tmp_path, request):
    """prefill_server as a fixture; parametrize it indirectly with FakePrefill options (encoding, rot)."""
    with prefill_server(tmp_path, **getattr(request, "param", {})) as served:
        yield served
