#!/usr/bin/env python3
"""Stop on source drift. Review the model before updating any digest."""
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PINS = {
    "xkv-bridge/xkv/wire.py": "4e4b03bb45eea834ec90e2bb56990367ef4f7bd469b5f10e77146bd8535eccb7",
    "layer-splice/layersplice/spec_verify_batch.py": "77269b06a0eb7c80a4e5ea39a41f5e419de454b740d17b76788976fe0b0db7ff",
    "layer-splice/native/splice-core/src/driver.zig": "9c669917c915b696d3fa3c8f2a7c02cde8b1f9b1e253e5111c6601b7aaa1e6be",
    "layer-splice/layersplice/ls_bench.py": "9253dea0f2e8ac726cda138402f74b3abec49a40432c5efa4b31ac08eed12d1b",
    "layer-splice/native/ls_worker_llamacpp.cpp": "7a88d2c7069f426f2ecfea5e9dc261241cdf642ab6173f9560c0e22cbc4a73f9",
    "layer-splice/native/econ_gate.h": "110368b4f8a1e77c75cfc7203e6e301395e52e8175727bf586d4d836a1b9d4a2",
    "layer-splice/native/cuda_verify.h": "e9d0dcf7bced402c7732093ef81a2d31b57bc1b75ae4d34bd3650e8e7ae4441e",
    "layer-splice/native/llama-cuda-verify.patch": "ab28e3b06a02ea80cc09b21504fc66d0f28661208631dbccdf41d7429e63e3c1",
}

if __name__ == "__main__":
    stale = [name for name, digest in PINS.items()
             if sha256((ROOT / name).read_bytes()).hexdigest() != digest]
    if stale:
        raise SystemExit("Lean model needs review: " + ", ".join(stale))
    print(f"{len(PINS)} source pins match")
