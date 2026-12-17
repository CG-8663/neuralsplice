#!/usr/bin/env python3
"""Stop on source drift. Review the model before updating any digest."""
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PINS = {
    "layer-splice/layersplice/ls_bench.py": "9253dea0f2e8ac726cda138402f74b3abec49a40432c5efa4b31ac08eed12d1b",
    "layer-splice/native/ls_worker_llamacpp.cpp": "22d3ba703941755cd71716d262539dde28fe78d5a6b202beab835bdbfe8375f9",
    "layer-splice/native/econ_gate.h": "110368b4f8a1e77c75cfc7203e6e301395e52e8175727bf586d4d836a1b9d4a2",
    "layer-splice/native/cuda_verify.h": "e9d0dcf7bced402c7732093ef81a2d31b57bc1b75ae4d34bd3650e8e7ae4441e",
    "layer-splice/native/llama-cuda-verify.patch": "16fef2505da1e64f4212d1f705646dbf6db42c2879d26674802c124fba1e67f6",
}

if __name__ == "__main__":
    stale = [name for name, digest in PINS.items()
             if sha256((ROOT / name).read_bytes()).hexdigest() != digest]
    if stale:
        raise SystemExit("Lean model needs review: " + ", ".join(stale))
    print(f"{len(PINS)} source pins match")
