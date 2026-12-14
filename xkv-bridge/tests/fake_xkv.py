"""In-process XKV fixtures for other lanes' subprocess integration tests.

The repo lane boundary (tools/boundaries.py) forbids other lanes importing `xkv`, so composer's wire-level
router test drives this script instead of importing the package:

    python tests/fake_xkv.py node REPORT    binds a prefill node that answers each REQUEST by streaming real
                                            XKV frames through transport.send
    python tests/fake_xkv.py service REPORT runs a real xkv.service.Service whose fake engine writes the
                                            wire.Sequence that transport.receive assembled into REPORT

Each form prints `PORT <n>` on stdout once bound, then serves forever. REPORT gets one JSON object
describing what crossed the wire. Run it with an interpreter that has xkv-bridge's dependencies
(e.g. `uv run --project xkv-bridge python tests/fake_xkv.py ...`).
"""

from __future__ import annotations

import json
import os
import socket
import sys
from pathlib import Path

import numpy as np

from xkv import node, tensor
from xkv.engines import ggml_state
from xkv.service import Service, endpoint

N_LAYERS, N_HEAD, HEAD_DIM = 2, 2, 8
# sha256 of b"fake-xkv-weights". The admission proof must carry this, not the label.
WEIGHT = {
    "scheme": "float", "type": "BF16",
    "content_hash": "246826bfa93e7216843331994fa40d5b2ff28c7fb9baef84a2df8603720e0643",
}


class _Prefill:
    model_id = "fake-model"
    weight_precision = WEIGHT

    def prefill(self, tokens):
        shape = (N_HEAD, len(tokens), HEAD_DIM)
        layers = [np.full(shape, 100.0 * i + 1, dtype=np.float32) for i in range(N_LAYERS)]
        state = ggml_state.GgmlSeqState(
            0, np.arange(len(tokens), dtype=np.int32), False, 0, 0,
            [tensor.encode(a, "f16") for a in layers], [tensor.encode(-a, "f16") for a in layers],
        )
        # Zero scripted producer time: the client wall is the measurement. A scripted
        # millisecond here would exceed loopback and the admission gate would refuse.
        return {"next": 77, "prefill_ms": 0.0, "export_ms": 0.0}, ggml_state.emit(state)


class _Engine:
    """The service's decode engine: remote() records the Sequence transport.receive assembled."""

    model_id = "fake-model"
    weight_precision = WEIGHT

    def __init__(self, report: Path) -> None:
        self._report = report

    def remote(self, seq, n_gen: int) -> dict:
        self._report.write_text(json.dumps({
            "desc": json.loads(seq.desc.to_json()),
            "k0_shape": list(seq.k[0].decode().shape),
            "kv_pairs": len(seq.k),
        }))
        return {
            "tokens": ([77, 5, 6] + [0] * n_gen)[:n_gen],
            "margins": [0.9] * n_gen,
            "step_ms": [0.0] * n_gen,
            "detail": {"fake": True},
        }

    def local(self, tokens, n_gen: int) -> dict:
        # Deliberately differ from the remote path to catch self-comparison.
        return {"tokens": [9] * n_gen, "margins": [0.9] * n_gen,
                "step_ms": [1.0] * n_gen, "prefill_ms": 1.0}


def main(argv: list[str]) -> int:
    role, report = argv[0], Path(argv[1])
    if role == "node":
        report.write_text(json.dumps({"num_hidden_layers": N_LAYERS, "num_key_value_heads": N_HEAD,
                                      "head_dim": HEAD_DIM, "rope_theta": 1e6}))
        listener = socket.create_server(("127.0.0.1", 0))
        print(f"PORT {listener.getsockname()[1]}", flush=True)
        node.serve_prefill(_Prefill(), str(report), listener)
        return 0
    elif role == "service":
        proof_path = os.environ.get("XKV_OFFLOAD_PROOF")
        proofs = [json.loads(Path(proof_path).read_text())] if proof_path else []
        allowed = [a for a in argv[2:] if not a.startswith("--")]
        srv = Service(
            ("127.0.0.1", 0), _Engine(report), "fake", allow_prefill=list(map(endpoint, allowed)),
            proofs=proofs, require_admission=bool(proofs),
        )
        if "--poison-digest" in argv:
            # Claim a held prefix the receiver does not hold; the next handoff must fall back
            # to the full transfer and reseed (composer test_router.py, xkv test_delta_prefix.py).
            for a in allowed:
                srv.prefix_cache[endpoint(a)] = {("fake", "ab" * 32): None}
    else:
        print("usage: fake_xkv.py node|service REPORT", file=sys.stderr)
        return 2
    print(f"PORT {srv.server_address[1]}", flush=True)
    srv.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
