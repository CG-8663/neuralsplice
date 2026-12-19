#!/usr/bin/env python3
"""Stop on source drift. Review the model before updating any digest."""
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PINS = {
    "xkv-bridge/xkv/wire.py": "4e4b03bb45eea834ec90e2bb56990367ef4f7bd469b5f10e77146bd8535eccb7",
    "layer-splice/layersplice/spec_verify_batch.py": "77269b06a0eb7c80a4e5ea39a41f5e419de454b740d17b76788976fe0b0db7ff",
    "layer-splice/native/splice-core/src/driver.zig": "f3b46d2ba63d9d97ddc252a1b70186cd705b4448e337d9d6b8831d401086120b",
    "layer-splice/native/ls_q4_rejection.h": "1526bc5ff1accede9b7be9154f4cd58c80172f6245aa97564779d2e19a4f00c0",
    "layer-splice/native/ls_q4_sample_window.h": "10df7e7fe1db08985574ae1c05dd4dacaf1e6f8d122d803bf902edb8e14d14c2",
    "layer-splice/layersplice/ls_bench.py": "9253dea0f2e8ac726cda138402f74b3abec49a40432c5efa4b31ac08eed12d1b",
    "layer-splice/native/ls_worker_llamacpp.cpp": "0b43b315aa4db57c4d56552cf39d790aa3d71c159f1b13a3bc8c758be2846612",
    "layer-splice/native/econ_gate.h": "110368b4f8a1e77c75cfc7203e6e301395e52e8175727bf586d4d836a1b9d4a2",
    "layer-splice/native/cuda_verify.h": "8e2fe9ea7982cd218452a55cd5282bdf346ce469ffaa7fa23a8152120b021f8a",
    "layer-splice/native/llama-cuda-verify.patch": "ab28e3b06a02ea80cc09b21504fc66d0f28661208631dbccdf41d7429e63e3c1",
}

if __name__ == "__main__":
    stale = [name for name, digest in PINS.items()
             if sha256((ROOT / name).read_bytes()).hexdigest() != digest]
    if stale:
        raise SystemExit("Lean model needs review: " + ", ".join(stale))
    print(f"{len(PINS)} source pins match")
