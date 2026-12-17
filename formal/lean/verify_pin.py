#!/usr/bin/env python3
"""Stop on source drift. Review the model before updating any digest."""
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PINS = {
    "xkv-bridge/xkv/wire.py": "4e4b03bb45eea834ec90e2bb56990367ef4f7bd469b5f10e77146bd8535eccb7",
    "layer-splice/layersplice/spec_verify_batch.py": "59a7fad9d0eb7ed57596e0d6b930cec714049eaccd505af50d532d25d08554f7",
    "layer-splice/native/splice-core/src/driver.zig": "d2763b248b928ef2eb11c112a45c4416988a460eb51a06593b7e256f8880c0de",
    "layer-splice/layersplice/ls_bench.py": "9253dea0f2e8ac726cda138402f74b3abec49a40432c5efa4b31ac08eed12d1b",
    "layer-splice/native/ls_worker_llamacpp.cpp": "c81f1cd81c29d989afda22978715db55911daea7df870b0993896ea1bf89e49c",
    "layer-splice/native/econ_gate.h": "110368b4f8a1e77c75cfc7203e6e301395e52e8175727bf586d4d836a1b9d4a2",
    "layer-splice/native/cuda_verify.h": "e9d0dcf7bced402c7732093ef81a2d31b57bc1b75ae4d34bd3650e8e7ae4441e",
    "layer-splice/native/llama-cuda-verify.patch": "8ff767183e34cac70da6c13a72cdecb58417a24db6ede7641e1a84ca54dd0807",
}

if __name__ == "__main__":
    stale = [name for name, digest in PINS.items()
             if sha256((ROOT / name).read_bytes()).hexdigest() != digest]
    if stale:
        raise SystemExit("Lean model needs review: " + ", ".join(stale))
    print(f"{len(PINS)} source pins match")
